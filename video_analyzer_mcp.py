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

import asyncio
import base64
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FFMPEG_BIN = None  # Set by ensure_ffmpeg() below

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_VISION_MODEL = "llava:7b"  # 4.1 GB vision model, fits on 8GB VRAM
FRAMES_DIR_WIDTH = 720
FRAMES_FPS = 0.5
MAX_FRAMES = 6  # Keep under Ollama's 4096 token context limit (~6 frames at 720px)
OLLAMA_NUM_CTX = 8192  # Ollama context window for multi-frame prompts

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
# Helpers
# ---------------------------------------------------------------------------


def ensure_ffmpeg() -> str:
    """Locate ffmpeg, installing via winget or portable download if missing.

    Returns the path to the ffmpeg executable.
    Raises RuntimeError if ffmpeg cannot be found or installed.
    """
    # 1. Check PATH
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    # 2. Try to install via winget
    print("ffmpeg not found on PATH. Attempting to install via winget...", file=sys.stderr)
    result = subprocess.run(
        ["winget", "install", "ffmpeg", "--accept-package-agreements", "--accept-source-agreements"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 0:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            return ffmpeg

    # 3. Download portable ffmpeg from gyan.dev (no install needed)
    print("winget install failed or ffmpeg not on PATH. Downloading portable ffmpeg...", file=sys.stderr)
    try:
        import tempfile
        import urllib.request
        import zipfile

        url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        tmpdir = Path(tempfile.mkdtemp(prefix="ffmpeg_portable_"))
        zip_path = tmpdir / "ffmpeg.zip"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir)
        # Find ffmpeg.exe in extracted folder
        for exe in tmpdir.rglob("*/bin/ffmpeg.exe"):
            return str(exe)
        for exe in tmpdir.rglob("ffmpeg.exe"):
            return str(exe)
    except Exception as e:
        print(f"Portable ffmpeg download failed: {e}", file=sys.stderr)

    raise RuntimeError(
        "ffmpeg not found on PATH, winget install failed, "
        "and portable download failed. Install ffmpeg manually "
        "(e.g., 'winget install ffmpeg') and ensure it is on PATH."
    )


FFMPEG_BIN = None  # Lazily populated by get_ffmpeg()


def get_ffmpeg() -> str:
    """Get ffmpeg path, installing via winget on first use if missing."""
    global FFMPEG_BIN
    if FFMPEG_BIN is None:
        FFMPEG_BIN = ensure_ffmpeg()
    return FFMPEG_BIN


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


def _run_ffmpeg(args: List[str], timeout: int = 120) -> subprocess.CompletedProcess:
    """Run ffmpeg, raising on failure."""
    return subprocess.run(
        [get_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y"] + args,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def extract_frames(video_path: str, tmpdir: str) -> List[str]:
    """Extract keyframes from an MP4. Returns list of frame image paths."""
    frame_pattern = os.path.join(tmpdir, "frame_%03d.jpg")
    result = _run_ffmpeg([
        "-i", video_path,
        "-vf", f"fps={FRAMES_FPS},scale={FRAMES_DIR_WIDTH}:-2",
        "-frames:v", str(MAX_FRAMES),
        frame_pattern,
    ])
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {result.stderr}")
    return sorted(
        os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.startswith("frame_")
    )


def extract_audio(video_path: str, tmpdir: str) -> Optional[str]:
    """Extract 16 kHz mono WAV audio. Returns path or None if no audio."""
    wav_path = os.path.join(tmpdir, "audio.wav")
    result = _run_ffmpeg([
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        wav_path,
    ])
    if result.returncode != 0:
        # No audio stream is not fatal
        return None
    return wav_path if os.path.exists(wav_path) else None


def transcribe_audio(wav_path: str, language: Optional[str] = None,
                     translate: bool = False,
                     return_segments: bool = False) -> str:
    """Transcribe WAV audio with faster-whisper (multilingual).

    Model/device are configurable via env vars (defaults preserve the
    original CUDA + large-v3 behaviour):
        WHISPER_MODEL         default 'large-v3'
        WHISPER_DEVICE        default 'cuda'
        WHISPER_COMPUTE_TYPE  default 'float16'

    Args:
        wav_path: Path to the WAV file.
        language: Language code (e.g., 'en', 'es', 'fr') or None for auto-detect.
        translate: If True, translate to English instead of transcribing.
        return_segments: If True, return (text, segments) tuple where segments
            are Whisper segment objects with start/end timestamps for SRT generation.

    Returns:
        Transcript string, prefixed with detected language (e.g., '[es] ...').
        Or (transcript, segments) tuple if return_segments=True.
    """
    from faster_whisper import WhisperModel
    import numpy as np
    import wave

    model = WhisperModel(
        os.environ.get("WHISPER_MODEL", "large-v3"),
        device=os.environ.get("WHISPER_DEVICE", "cuda"),
        compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "float16"),
    )

    # Read WAV using stdlib wave to avoid av/metadata_errors incompatibility
    with wave.open(wav_path, "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    # Convert to mono float32 numpy array
    if sample_width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        audio = np.frombuffer(raw, dtype=np.float32)

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    task = "translate" if translate else "transcribe"
    segments, info = model.transcribe(audio, beam_size=5,
                                      language=language, task=task)
    # faster-whisper returns a lazy generator; materialize it once so the
    # text join below does not exhaust it before segments are returned.
    segments = list(segments)
    detected = info.language or "unknown"
    prefix = f"[{detected}]" + (" (translated)" if translate else "")
    text = f"{prefix} " + " ".join(seg.text for seg in segments)

    if return_segments:
        return text, segments
    return text


def format_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
    td = __import__('datetime').timedelta(seconds=seconds)
    total_ms = int(td.total_seconds() * 1000)
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    millis = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segments_to_srt(segments) -> str:
    """Convert Whisper segments to SRT subtitle format."""
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        text = seg.text.strip()
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def generate_subtitles(video_path: str, subtitles_path: str,
                       language: Optional[str] = None,
                       translate: bool = False,
                       wav_path: Optional[str] = None) -> str:
    """Generate soft subtitles (.srt) for a video clip.

    Args:
        video_path: Path to the source MP4 file.
        subtitles_path: Path where the .srt file will be written.
        language: Audio language code or None for auto-detect.
        translate: If True, translate to English instead of transcribing.
        wav_path: Optional pre-extracted WAV audio path. If provided,
            audio extraction is skipped and this file is used instead.

    Returns:
        Path to the generated .srt file, or error message.
    """
    import tempfile
    import wave
    import numpy as np
    import os

    # Use pre-extracted WAV if provided, otherwise extract from video.
    # Transcription must run while the temp dir (which holds the WAV) exists.
    if wav_path is not None:
        if not os.path.exists(wav_path):
            return f"Error: WAV file not found: {wav_path}"
        text, segments = transcribe_audio(wav_path, language=language,
                                          translate=translate,
                                          return_segments=True)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = os.path.join(tmpdir, "audio.wav")
            result = _run_ffmpeg([
                "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1", tmp_wav,
            ])
            if result.returncode != 0 or not os.path.exists(tmp_wav):
                return f"Error: Could not extract audio from {video_path}"
            text, segments = transcribe_audio(tmp_wav, language=language,
                                              translate=translate,
                                              return_segments=True)

    # Write SRT file
    srt_content = segments_to_srt(segments)
    with open(subtitles_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    return subtitles_path


def mux_subtitles_command(video_path: str, subtitles_path: str,
                          output_path: str) -> str:
    """Generate ffmpeg command to mux soft subtitles into an MP4.

    Returns the ffmpeg command string (ready to run).
    """
    return (
        f'ffmpeg -hide_banner -loglevel error -i "{video_path}" '
        f'-i "{subtitles_path}" -c copy -c:s mov_text -y "{output_path}"'
    )


def mux_subtitles(video_path: str, subtitles_path: str,
                  output_path: Optional[str] = None) -> str:
    """Mux soft subtitles into an MP4 by running ffmpeg directly.

    If output_path is None, defaults to <video>.subtitled.mp4.
    Returns the output path on success, or an error message.
    """
    import os
    import subprocess

    if output_path is None:
        base, _ = os.path.splitext(video_path)
        output_path = f"{base}.subtitled.mp4"

    cmd = mux_subtitles_command(video_path, subtitles_path, output_path)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        return f"Error muxing subtitles: {result.stderr}"
    return output_path


def image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def analyze_with_ollama(frames_b64: List[str], question: str,
                        transcript: Optional[str] = None) -> str:
    """Send frames (+optional transcript) to Ollama vision model.
    Uses keep_alive: 0 so the model unloads from VRAM immediately."""
    import httpx

    # Build text content
    text_parts = [f"Question: {question}"]
    if transcript:
        text_parts.append(f"Audio transcript: {transcript}")
    text_parts.append(
        "Answer concisely. If the answer is yes/no, start with YES or NO."
    )

    messages = [{
        "role": "user",
        "content": "\n".join(text_parts),
        "images": frames_b64,  # Ollama expects images as base64 array
    }]

    payload = {
        "model": OLLAMA_VISION_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": 0,  # Unload model from VRAM immediately
        "options": {"num_ctx": OLLAMA_NUM_CTX},
    }

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data.get("message", {}).get("content", "")


def find_clip_files(folder: str, date_str: Optional[str] = None) -> List[Dict[str, Any]]:
    """Find MP4 files in folder, optionally filtered by date prefix.
    
    Matches filenames containing YYYYMMDD (e.g., Garage Camera_00_20261217192801.mp4).
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        return []

    clips = []
    date_compact = None
    if date_str:
        # Convert YYYY-MM-DD to YYYYMMDD for filename matching
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            date_compact = dt.strftime("%Y%m%d")
        except ValueError:
            pass

    for f in sorted(folder_path.rglob("*.mp4")):
        if date_compact and date_compact not in f.name:
            continue
        stat = f.stat()
        clips.append({
            "path": str(f),
            "name": f.name,
            "size": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime),
        })
    return clips



def ocr_image(image_path: str) -> List[Dict[str, Any]]:
    """Run EasyOCR on a single image. Lazy-loads EasyOCR only when called.
    Returns list of {text, confidence, bbox} dicts."""
    import easyocr

    reader = easyocr.Reader(['en'], gpu=False)  # CPU-only to avoid VRAM contention
    results = reader.readtext(image_path)

    return [
        {
            "text": text,
            "confidence": round(float(conf), 3),
            "bbox": [[round(float(x), 1), round(float(y), 1)] for x, y in bbox],
        }
        for bbox, text, conf in results
    ]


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
                        import shutil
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
                            import shutil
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
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="IP Camera Video Analyzer")
    sub = parser.add_subparsers(dest="command", required=True)

    # analyze_video subcommand
    ap = sub.add_parser("analyze", help="Analyze a single video file")
    ap.add_argument("--video", required=True, help="Path to MP4 file")
    ap.add_argument("--question", required=True, help="Question to answer")
    ap.add_argument("--audio", action="store_true", help="Include audio transcription")
    ap.add_argument("--language", default=None, help="Language code (e.g., 'es', 'fr')")
    ap.add_argument("--translate", action="store_true", help="Translate audio to English")
    ap.add_argument("--subtitles", action="store_true", help="Generate soft subtitles")
    ap.add_argument("--mux-subtitles", action="store_true", help="Mux subtitles into MP4")

    # check_clips_by_date subcommand
    ap2 = sub.add_parser("check", help="Analyze all clips from a date")
    ap2.add_argument("--date", required=True, help="Date in YYYY-MM-DD format")
    ap2.add_argument("--question", required=True, help="Question to answer")
    ap2.add_argument("--folder", default=r"D:\Reolink", help="Directory containing clips")
    ap2.add_argument("--audio", action="store_true", help="Include audio transcription")
    ap2.add_argument("--language", default=None, help="Language code")
    ap2.add_argument("--translate", action="store_true", help="Translate audio to English")
    ap2.add_argument("--subtitles", action="store_true", help="Generate soft subtitles")

    # OCR subcommand
    ap3 = sub.add_parser("ocr", help="OCR analysis of a video")
    ap3.add_argument("--video", required=True, help="Path to MP4 file")
    ap3.add_argument("--question", required=True, help="What text to look for")

    args = parser.parse_args()

    if args.command == "analyze":
        result = asyncio.run(analyze_video(
            video_path=args.video,
            question=args.question,
            include_audio=args.audio,
            language=args.language,
            translate=args.translate,
            subtitles=args.subtitles,
        ))
        print(result)
        if args.subtitles and args.mux_subtitles:
            # Re-run with auto-mux: extract subtitles and run ffmpeg
            import tempfile
            import os as _os
            import subprocess
            try:
                video_path = validate_path(args.video, must_be_file=True)
                with tempfile.TemporaryDirectory() as tmpdir:
                    srt = _os.path.join(tmpdir, "subs.srt")
                    r = generate_subtitles(video_path, srt,
                                          language=args.language,
                                          translate=args.translate)
                    if not r.startswith("Error:"):
                        out = mux_subtitles(video_path, srt)
                        print(f"\nMuxed: {out}")
            except Exception as e:
                print(f"\nMux error: {e}")

    elif args.command == "check":
        result = asyncio.run(check_clips_by_date(
            date=args.date,
            question=args.question,
            folder=args.folder,
            include_audio=args.audio,
            language=args.language,
            translate=args.translate,
            subtitles=args.subtitles,
        ))
        print(result)

    elif args.command == "ocr":
        result = asyncio.run(analyze_video_ocr(
            video_path=args.video,
            question=args.question,
        ))
        print(result)

    else:
        mcp.run()
