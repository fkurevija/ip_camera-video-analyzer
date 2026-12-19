#!/usr/bin/env python3
"""
IP Camera Video Analyzer MCP Server

Provides on-demand video analysis via FastMCP over stdio.
Two tiers:
  Tier 1 (default): Extract still frames via ffmpeg + optional Whisper audio
    transcription, analyze with Ollama vision model, then fully unload VRAM.
  Tier 2 (native_video): Placeholder for raw .mp4 escalation.

Designed for zero-idle-GPU: Ollama model is unloaded after each call
(keep_alive: 0), and the MCP server process exits when stdin closes.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastmcp import FastMCP

# Helpers live in src/video_analyzer_helpers.py and are re-exported here so
# existing imports of these names from video_analyzer_mcp keep working.
from video_analyzer_helpers import (  # noqa: F401 - re-exported for backwards compatibility
    FRAMES_DIR_WIDTH,
    FRAMES_FPS,
    MAX_FRAMES,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    OLLAMA_VISION_MODEL,
    analyze_with_ollama,
    extract_audio,
    extract_frames,
    find_clip_files,
    format_timestamp,
    generate_subtitles,
    get_ffmpeg,
    image_to_base64,
    mux_subtitles,
    mux_subtitles_command,
    ocr_image,
    segments_to_srt,
    transcribe_audio,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Allowed footage roots — paths outside these are rejected to prevent
# path traversal / arbitrary file reads via the MCP tools.
# Edit FOOTAGE_ALLOWED_ROOTS when adding new camera directories.
FOOTAGE_ALLOWED_ROOTS = [
    r"D:\Reolink",
    r"D:\TP-Link",
    r"D:\Backups",
]

mcp = FastMCP("ip-camera-video-analyzer")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_path(path_str: str, must_be_file: bool = False) -> str:
    """Validate that a path is under an allowed footage root.

    Resolves the path (following symlinks), rejects '..' traversal,
    symlinks outside allowed roots, and any path not under
    FOOTAGE_ALLOWED_ROOTS. Returns the resolved absolute path string.

    Raises ValueError if the path is invalid or not allowed.
    """
    p = Path(path_str)
    # Reject relative paths with '..' before resolution
    if ".." in p.parts:
        raise ValueError(f"Path contains '..' traversal: {path_str}")

    try:
        resolved = p.resolve()
    except (OSError, ValueError) as e:
        raise ValueError(f"Cannot resolve path {path_str}: {e}")

    # Reject symlinks that point outside allowed roots
    if p.is_symlink():
        if not resolved.is_relative_to(tuple(FOOTAGE_ALLOWED_ROOTS)):
            raise ValueError(f"Symlink target outside allowed roots: {path_str}")

    # Check the path is under an allowed root
    if not any(
        resolved.is_relative_to(root) for root in map(Path, FOOTAGE_ALLOWED_ROOTS)
    ):
        raise ValueError(
            f"Path outside allowed footage roots: {resolved} "
            f"(allowed: {FOOTAGE_ALLOWED_ROOTS})"
        )

    if must_be_file and not resolved.is_file():
        raise ValueError(f"Not a file or does not exist: {resolved}")

    return str(resolved)


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def analyze_video(
    video_path: str,
    question: str,
    include_audio: bool = False,
    mode: str = "frames",
    language: Optional[str] = None,
    translate: bool = False,
    subtitles: bool = False,
) -> str:
    """Analyze a single local MP4 video file.

    Args:
        video_path: Absolute path to the .mp4 file.
        question: Question to answer about the video.
        include_audio: Whether to extract and transcribe audio.
        mode: "frames" (default) or "native_video" (placeholder).
        language: Audio language code (e.g., 'en', 'es', 'fr') or None for auto-detect.
        translate: If True, translate audio to English instead of transcribing.
        subtitles: If True and include_audio is True, generate soft subtitles (.srt)
            alongside the clip. Default subtitles are soft (separate .srt track).
            Use mux_subtitles_command() to merge into the MP4.
    """
    if mode == "native_video":
        return (
            "native_video mode is not yet implemented. "
            "Use mode='frames' for still-frame analysis."
        )

    try:
        video_path = validate_path(video_path, must_be_file=True)
    except ValueError as e:
        return f"Error: {e}"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            frames = extract_frames(video_path, tmpdir)
        except Exception as e:
            return f"Error: ffmpeg frame extraction failed: {e}"
        frames_b64 = [image_to_base64(f) for f in frames]

        # Optional audio + subtitles
        transcript = None
        srt_path = None
        if include_audio:
            wav_path = extract_audio(video_path, tmpdir)
            if wav_path:
                transcript = transcribe_audio(wav_path, language=language,
                                              translate=translate)
                if subtitles:
                    srt_name = Path(video_path).stem + ".srt"
                    srt_path = os.path.join(tmpdir, srt_name)
                    srt_result = generate_subtitles(video_path, srt_path,
                                                    language=language,
                                                    translate=translate,
                                                    wav_path=wav_path)
                    if srt_result.startswith("Error:"):
                        srt_path = None
                    else:
                        final_srt = str(Path(video_path).with_suffix(".srt"))
                        shutil.copy2(srt_path, final_srt)
                        srt_path = final_srt

        result = analyze_with_ollama(frames_b64, question, transcript)

    if srt_path:
        mux_cmd = mux_subtitles_command(video_path, srt_path,
                                        str(Path(video_path).with_suffix(".subtitled.mp4")))
        result += f"\n\nSoft subtitles saved: {srt_path}\n"
        result += f"To mux into MP4: {mux_cmd}"

    return result


@mcp.tool()
async def check_clips_by_date(
    date: str,
    question: str,
    folder: str = r"D:\Reolink",
    include_audio: bool = False,
    mode: str = "frames",
    language: Optional[str] = None,
    translate: bool = False,
    subtitles: bool = False,
) -> str:
    """Analyze all clips from a specific date folder.

    Args:
        date: Date string in YYYY-MM-DD format (matches filename prefix).
        question: Question to answer about the clips.
        folder: Directory containing MP4 clips.
        include_audio: Whether to extract and transcribe audio.
        mode: "frames" (default) or "native_video".
        language: Audio language code (e.g., 'en', 'es', 'fr') or None for auto-detect.
        translate: If True, translate audio to English instead of transcribing.
        subtitles: If True and include_audio is True, generate soft subtitles (.srt)
            alongside each clip.
    """
    try:
        folder = validate_path(folder)
    except ValueError as e:
        return f"Error: {e}"

    clips = find_clip_files(folder, date)
    if not clips:
        return f"No clips found in {folder} for date {date}"

    results = []
    srt_files = []
    for clip in clips:
        with tempfile.TemporaryDirectory() as tmpdir:
            frames = extract_frames(clip["path"], tmpdir)
            frames_b64 = [image_to_base64(f) for f in frames]

            transcript = None
            srt_path = None
            if include_audio:
                wav_path = extract_audio(clip["path"], tmpdir)
                if wav_path:
                    transcript = transcribe_audio(wav_path, language=language,
                                                  translate=translate)
                    if subtitles:
                        srt_name = Path(clip["path"]).stem + ".srt"
                        srt_path = os.path.join(tmpdir, srt_name)
                        srt_result = generate_subtitles(clip["path"], srt_path,
                                                        language=language,
                                                        translate=translate,
                                                        wav_path=wav_path)
                        if not srt_result.startswith("Error:"):
                            final_srt = str(Path(clip["path"]).with_suffix(".srt"))
                            shutil.copy2(srt_path, final_srt)
                            srt_path = final_srt
                            srt_files.append(srt_path)

            answer = analyze_with_ollama(frames_b64, question, transcript)
            results.append(
                f"\n--- {clip['name']} ({clip['size']} bytes) ---\n{answer}"
            )

    output = "\n".join(results)

    if srt_files:
        output += "\n\nSoft subtitles generated:\n"
        for srt in srt_files:
            mux_cmd = mux_subtitles_command(
                srt.replace(".srt", ".mp4"), srt,
                srt.replace(".srt", ".subtitled.mp4")
            )
            output += f"  {srt}\n  Mux: {mux_cmd}\n"

    return output



@mcp.tool()
async def analyze_video_ocr(
    video_path: str,
    question: str,
    mode: str = "frames",
) -> str:
    """Analyze a video for text using EasyOCR. Extracts frames and runs OCR on each.

    Args:
        video_path: Absolute path to the .mp4 file.
        question: What text to look for (e.g., "license plate", "delivery label").
        mode: "frames" (default) for still-frame OCR.
    """
    try:
        video_path = validate_path(video_path, must_be_file=True)
    except ValueError as e:
        return f"Error: {e}"

    all_results = []
    q_lower = question.lower().strip() if question else ""
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            frames = extract_frames(video_path, tmpdir)
        except Exception as e:
            return f"Error: ffmpeg frame extraction failed: {e}"
        for frame_path in frames:
            ocr_results = ocr_image(frame_path)
            for result in ocr_results:
                text = result["text"]
                # If a question was provided, filter to matching text only
                if q_lower and q_lower not in text.lower():
                    continue
                all_results.append(
                    f"{os.path.basename(frame_path)}: '{text}' "
                    f"(confidence: {result['confidence']})"
                )

    if not all_results:
        return "No text detected in any frames."

    return "\n".join(all_results)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Delegate to the CLI entry point: no arguments runs the MCP server over
    # stdio, subcommands run the matching CLI operation.
    from video_analyzer_cli import main

    raise SystemExit(main())
