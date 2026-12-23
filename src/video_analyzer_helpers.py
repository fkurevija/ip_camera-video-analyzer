#!/usr/bin/env python3
"""
Pure helper functions for the IP camera video analyzer.

Everything here is side-effect light: ffmpeg invocation, audio extraction,
Whisper transcription, SRT generation, base64 image encoding, Ollama calls,
clip discovery and OCR. Server policy (the footage allowlist) and the MCP
tool wrappers live in ``src/video_analyzer_mcp.py``; the CLI entry point lives
in ``src/video_analyzer_cli.py``.

Heavy optional dependencies (faster-whisper, httpx, easyocr, numpy) are
imported lazily inside the functions that need them so importing this module
stays cheap.
"""

import base64
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FFMPEG_BIN = None  # Lazily populated by get_ffmpeg()

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_VISION_MODEL = "llava:7b"  # 4.1 GB vision model, fits on 8GB VRAM
FRAMES_DIR_WIDTH = 720
FRAMES_FPS = 0.5
MAX_FRAMES = 6  # Keep under Ollama's 4096 token context limit (~6 frames at 720px)
OLLAMA_NUM_CTX = 8192  # Ollama context window for multi-frame prompts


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


def get_ffmpeg() -> str:
    """Get ffmpeg path, installing via winget on first use if missing."""
    global FFMPEG_BIN
    if FFMPEG_BIN is None:
        FFMPEG_BIN = ensure_ffmpeg()
    return FFMPEG_BIN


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
    result = _run_ffmpeg(
        [
            "-i",
            video_path,
            "-vf",
            f"fps={FRAMES_FPS},scale={FRAMES_DIR_WIDTH}:-2",
            "-frames:v",
            str(MAX_FRAMES),
            frame_pattern,
        ]
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {result.stderr}")
    return sorted(os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.startswith("frame_"))


def extract_audio(video_path: str, tmpdir: str) -> Optional[str]:
    """Extract 16 kHz mono WAV audio. Returns path or None if no audio."""
    wav_path = os.path.join(tmpdir, "audio.wav")
    result = _run_ffmpeg(
        [
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            wav_path,
        ]
    )
    if result.returncode != 0:
        # No audio stream is not fatal
        return None
    return wav_path if os.path.exists(wav_path) else None


def transcribe_audio(
    wav_path: str, language: Optional[str] = None, translate: bool = False, return_segments: bool = False
) -> str:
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
        wf.getframerate()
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
    segments, info = model.transcribe(audio, beam_size=5, language=language, task=task)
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
    td = __import__("datetime").timedelta(seconds=seconds)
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


def generate_subtitles(
    video_path: str,
    subtitles_path: str,
    language: Optional[str] = None,
    translate: bool = False,
    wav_path: Optional[str] = None,
) -> str:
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

    # Use pre-extracted WAV if provided, otherwise extract from video.
    # Transcription must run while the temp dir (which holds the WAV) exists.
    if wav_path is not None:
        if not os.path.exists(wav_path):
            return f"Error: WAV file not found: {wav_path}"
        text, segments = transcribe_audio(wav_path, language=language, translate=translate, return_segments=True)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = os.path.join(tmpdir, "audio.wav")
            result = _run_ffmpeg(
                [
                    "-i",
                    video_path,
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    tmp_wav,
                ]
            )
            if result.returncode != 0 or not os.path.exists(tmp_wav):
                return f"Error: Could not extract audio from {video_path}"
            text, segments = transcribe_audio(tmp_wav, language=language, translate=translate, return_segments=True)

    # Write SRT file
    srt_content = segments_to_srt(segments)
    with open(subtitles_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    return subtitles_path


def mux_subtitles_command(video_path: str, subtitles_path: str, output_path: str) -> str:
    """Generate ffmpeg command to mux soft subtitles into an MP4.

    Returns the ffmpeg command string (ready to run).
    """
    return (
        f'ffmpeg -hide_banner -loglevel error -i "{video_path}" '
        f'-i "{subtitles_path}" -c copy -c:s mov_text -y "{output_path}"'
    )


def mux_subtitles(video_path: str, subtitles_path: str, output_path: Optional[str] = None) -> str:
    """Mux soft subtitles into an MP4 by running ffmpeg directly.

    If output_path is None, defaults to <video>.subtitled.mp4.
    Returns the output path on success, or an error message.
    """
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


def analyze_with_ollama(frames_b64: List[str], question: str, transcript: Optional[str] = None) -> str:
    """Send frames (+optional transcript) to Ollama vision model.
    Uses keep_alive: 0 so the model unloads from VRAM immediately."""
    import httpx

    # Build text content
    text_parts = [f"Question: {question}"]
    if transcript:
        text_parts.append(f"Audio transcript: {transcript}")
    text_parts.append("Answer concisely. If the answer is yes/no, start with YES or NO.")

    messages = [
        {
            "role": "user",
            "content": "\n".join(text_parts),
            "images": frames_b64,  # Ollama expects images as base64 array
        }
    ]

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
    Accepts a single folder path or a semicolon-separated list of paths.
    """
    clips = []
    date_compact = None
    if date_str:
        # Convert YYYY-MM-DD to YYYYMMDD for filename matching
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            date_compact = dt.strftime("%Y%m%d")
        except ValueError:
            pass

    # Support semicolon-separated folder lists (e.g. primary;fallback)
    folders = [f.strip() for f in folder.split(";") if f.strip()]

    for folder_str in folders:
        folder_path = Path(folder_str)
        if not folder_path.exists():
            continue
        for f in sorted(folder_path.rglob("*.mp4")):
            if date_compact and date_compact not in f.name:
                continue
            stat = f.stat()
            clips.append(
                {
                    "path": str(f),
                    "name": f.name,
                    "size": stat.st_size,
                    "mtime": datetime.fromtimestamp(stat.st_mtime),
                }
            )
    return clips


def ocr_image(image_path: str) -> List[Dict[str, Any]]:
    """Run EasyOCR on a single image. Lazy-loads EasyOCR only when called.
    Returns list of {text, confidence, bbox} dicts."""
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False)  # CPU-only to avoid VRAM contention
    results = reader.readtext(image_path)

    return [
        {
            "text": text,
            "confidence": round(float(conf), 3),
            "bbox": [[round(float(x), 1), round(float(y), 1)] for x, y in bbox],
        }
        for bbox, text, conf in results
    ]
