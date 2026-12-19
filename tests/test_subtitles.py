"""Integration tests for subtitle generation.

Exercises real ffmpeg audio extraction and real faster-whisper transcription
on small generated MP4 clips, then checks the resulting SRT file.

Speech is synthesised with ffmpeg's flite filter (no network / TTS install
needed). Whisper runs on CPU with the `tiny` model via env vars, so these
tests do not require CUDA.

Run with: python3 -m pytest tests/test_subtitles.py -v
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import video_analyzer_mcp as vam  # noqa: E402

# ---------------------------------------------------------------------------
# Skip guards
# ---------------------------------------------------------------------------

_HAS_FFMPEG = shutil.which("ffmpeg") is not None
try:
    import faster_whisper  # noqa: F401

    _HAS_WHISPER = True
except ImportError:
    _HAS_WHISPER = False

needs_ffmpeg = pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg not on PATH")
needs_whisper = pytest.mark.skipif(not _HAS_WHISPER, reason="faster-whisper not installed")

SRT_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}$")
SRT_CUE_RE = re.compile(r"^(\d+)\n(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n(.+)$")

# Layout of the speech fixture (seconds). Filled in by _build_speech_mp4.
SPEECH_GAP_S = 5.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ffmpeg(*args: str) -> None:
    """Run ffmpeg quietly; raise with stderr on failure."""
    cmd = [vam.get_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr}")


def _duration(path: Path) -> float:
    """Media duration in seconds via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return float(proc.stdout.strip())


def _srt_to_seconds(ts: str) -> float:
    """Parse 'HH:MM:SS,mmm' back to seconds."""
    hms, ms = ts.split(",")
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(ms) / 1000.0


def _parse_srt(text: str):
    """Parse SRT content into a list of (index, start_s, end_s, body) tuples.

    Raises AssertionError on any malformed block.
    """
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    cues = []
    for block in blocks:
        m = SRT_CUE_RE.match(block.strip())
        assert m, f"malformed SRT block: {block!r}"
        cues.append(
            (
                int(m.group(1)),
                _srt_to_seconds(m.group(2)),
                _srt_to_seconds(m.group(3)),
                m.group(4),
            )
        )
    return cues


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def whisper_cpu_env():
    """Point transcribe_audio at a small CPU model for the whole module."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WHISPER_MODEL", "tiny")
        mp.setenv("WHISPER_DEVICE", "cpu")
        mp.setenv("WHISPER_COMPUTE_TYPE", "int8")
        yield


@pytest.fixture(scope="module")
def media_dir():
    with tempfile.TemporaryDirectory(prefix="subtitle_tests_") as td:
        yield Path(td)


@pytest.fixture(scope="module")
def speech_mp4(media_dir) -> Path:
    """MP4 with 16 kHz-resampled speech, a 5 s silent gap, then more speech.

    Video is a plain black 320x240 frame; audio is AAC in the container.
    """
    d = media_dir
    a = d / "sent_a.wav"
    gap = d / "gap.wav"
    b = d / "sent_b.wav"
    full = d / "speech_full.wav"
    out = d / "speech_test.mp4"

    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "flite=text='Hello there, this is the first sentence.':voice=slt",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(a),
    )
    _ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", str(SPEECH_GAP_S), "-c:a", "pcm_s16le", str(gap))
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "flite=text='And this is the second sentence.':voice=slt",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(b),
    )
    _ffmpeg(
        "-i",
        str(a),
        "-i",
        str(gap),
        "-i",
        str(b),
        "-filter_complex",
        "[0][1][2]concat=n=3:v=0:a=1[a]",
        "-map",
        "[a]",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(full),
    )
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x240:d=12:r=10",
        "-i",
        str(full),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    )
    return out


@pytest.fixture(scope="module")
def silent_mp4(media_dir) -> Path:
    """MP4 with a video stream only (no audio track)."""
    out = media_dir / "no_audio.mp4"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x240:d=2:r=10",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(out),
    )
    return out


# ---------------------------------------------------------------------------
# Deterministic formatting tests (no ffmpeg / Whisper needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0.0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (59.999, "00:00:59,999"),
        (61.25, "00:01:01,250"),
        (3661.5, "01:01:01,500"),
        (36000.0, "10:00:00,000"),
    ],
)
def test_format_timestamp_exact(seconds, expected):
    assert vam.format_timestamp(seconds) == expected


class _Seg:
    """Minimal stand-in for a faster-whisper Segment."""

    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


def test_segments_to_srt_exact_output():
    segs = [
        _Seg(0.0, 2.25, " Hello there."),
        _Seg(4.5, 6.0, "  Second line.  "),
    ]
    expected = "1\n00:00:00,000 --> 00:00:02,250\nHello there.\n\n2\n00:00:04,500 --> 00:00:06,000\nSecond line.\n"
    assert vam.segments_to_srt(segs) == expected


def test_segments_to_srt_empty():
    assert vam.segments_to_srt([]) == ""


# ---------------------------------------------------------------------------
# Integration: real ffmpeg audio extraction
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_extract_audio_produces_16k_mono_wav(speech_mp4, media_dir):
    out_dir = tempfile.mkdtemp(dir=media_dir)
    wav_path = vam.extract_audio(str(speech_mp4), out_dir)

    assert wav_path is not None
    assert os.path.exists(wav_path)
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        wav_secs = wf.getnframes() / wf.getframerate()
    assert wav_secs == pytest.approx(_duration(speech_mp4), abs=0.1)


@needs_ffmpeg
def test_extract_audio_no_audio_stream_returns_none(silent_mp4, media_dir):
    out_dir = tempfile.mkdtemp(dir=media_dir)
    assert vam.extract_audio(str(silent_mp4), out_dir) is None


# ---------------------------------------------------------------------------
# Integration: real Whisper transcription
# ---------------------------------------------------------------------------


@needs_ffmpeg
@needs_whisper
def test_transcribe_audio_real_whisper_returns_text_and_segments(whisper_cpu_env, speech_mp4, media_dir):
    out_dir = tempfile.mkdtemp(dir=media_dir)
    wav_path = vam.extract_audio(str(speech_mp4), out_dir)
    assert wav_path is not None

    text, segments = vam.transcribe_audio(wav_path, language="en", return_segments=True)

    assert text.startswith("[en]")
    lowered = text.lower()
    assert "hello" in lowered
    assert "second sentence" in lowered

    # Segments must be a concrete list (not an exhausted generator) and
    # carry monotonic timestamps inside the audio.
    assert isinstance(segments, list)
    assert len(segments) >= 1
    duration = _duration(speech_mp4)
    prev_end = 0.0
    for seg in segments:
        assert 0.0 <= seg.start < seg.end <= duration + 1.0
        assert seg.start >= prev_end - 1e-3
        prev_end = seg.end


# ---------------------------------------------------------------------------
# Integration: end-to-end SRT generation
# ---------------------------------------------------------------------------


@needs_ffmpeg
@needs_whisper
def test_generate_subtitles_writes_valid_srt(whisper_cpu_env, speech_mp4, media_dir):
    srt_path = media_dir / "speech_test.srt"
    if srt_path.exists():
        srt_path.unlink()

    result = vam.generate_subtitles(str(speech_mp4), str(srt_path), language="en")

    assert result == str(srt_path)
    assert srt_path.exists()
    content = srt_path.read_text(encoding="utf-8")
    assert content.strip(), "SRT file is empty; segments were not written"

    cues = _parse_srt(content)
    assert len(cues) >= 1

    # Sequential numbering starting at 1.
    assert [c[0] for c in cues] == list(range(1, len(cues) + 1))

    duration = _duration(speech_mp4)
    speech_end = duration  # trailing speech ends at the clip's audio end
    prev_end = 0.0
    for idx, start, end, body in cues:
        assert start < end, f"cue {idx}: start {start} >= end {end}"
        assert start >= prev_end - 1e-3, f"cue {idx} overlaps previous cue"
        assert end <= duration + 1.0, f"cue {idx} ends after clip ({end} > {duration})"
        assert body.strip(), f"cue {idx} has no text"
        prev_end = end

    # Speech starts at t=0 so the first cue should begin at (or right after) 0.
    assert cues[0][1] < 1.0

    # Speech runs to the end of the clip, so the last cue should reach close to it.
    assert cues[-1][2] >= speech_end - 1.5

    all_text = " ".join(c[3] for c in cues).lower()
    assert "sentence" in all_text


@needs_ffmpeg
@needs_whisper
def test_srt_timestamps_are_well_formed(whisper_cpu_env, speech_mp4, media_dir):
    srt_path = media_dir / "format_check.srt"
    vam.generate_subtitles(str(speech_mp4), str(srt_path), language="en")

    for line in srt_path.read_text(encoding="utf-8").splitlines():
        if " --> " in line:
            start, end = line.split(" --> ")
            assert SRT_TIME_RE.match(start), start
            assert SRT_TIME_RE.match(end), end


@needs_ffmpeg
@needs_whisper
def test_generate_subtitles_no_audio_returns_error(whisper_cpu_env, silent_mp4, media_dir):
    srt_path = media_dir / "no_audio.srt"
    result = vam.generate_subtitles(str(silent_mp4), str(srt_path), language="en")

    assert result.startswith("Error:")
    assert not srt_path.exists()


@needs_ffmpeg
@needs_whisper
def test_generate_subtitles_missing_input_returns_error(whisper_cpu_env, media_dir):
    srt_path = media_dir / "missing.srt"
    result = vam.generate_subtitles(str(media_dir / "does_not_exist.mp4"), str(srt_path), language="en")

    assert result.startswith("Error:")
    assert not srt_path.exists()
