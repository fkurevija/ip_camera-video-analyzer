"""Unit tests for video_analyzer_mcp.py.

External dependencies (ffmpeg, Ollama, EasyOCR, Whisper) are monkeypatched so
the suite runs offline. One test exercises ffmpeg for real since ffmpeg is
present on this host.
"""
import asyncio
import os
import shutil
import subprocess
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import video_analyzer_mcp as m


class TempDirSpy:
    """Stand-in for tempfile.TemporaryDirectory that actually cleans up on exit."""

    def __init__(self, path):
        self.path = path
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return str(self.path)

    def __exit__(self, *exc):
        self.exited = True
        for child in Path(self.path).iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        return False


def _fake_process(returncode=0, stderr=""):
    return subprocess.CompletedProcess(args=["ffmpeg"], returncode=returncode,
                                       stdout="", stderr=stderr)


# --------------------------------------------------------------------------- #
# analyze_video
# --------------------------------------------------------------------------- #
def test_analyze_video_file_not_found(tmp_path):
    missing = tmp_path / "does_not_exist.mp4"
    result = asyncio.run(m.analyze_video(str(missing), "what happened?"))
    assert result == f"Error: File not found: {missing}"


def test_analyze_video_native_video_placeholder(tmp_path):
    # native_video short-circuits before the file-existence check.
    result = asyncio.run(m.analyze_video("anything.mp4", "q", mode="native_video"))
    assert result == (
        "native_video mode is not yet implemented. "
        "Use mode='frames' for still-frame analysis."
    )


def test_analyze_video_happy_path(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")
    frame = tmp_path / "frame_000.jpg"
    frame.write_bytes(b"fake-jpg")

    spy = TempDirSpy(tmp_path)
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: [str(frame)])
    monkeypatch.setattr(m, "image_to_base64", lambda p: "b64-frames")

    calls = []
    monkeypatch.setattr(
        m, "analyze_with_ollama",
        lambda frames, question, transcript=None: calls.append((frames, question, transcript)) or "ANSWER",
    )

    result = asyncio.run(m.analyze_video(str(video), "q?", include_audio=True))

    assert result == "ANSWER"
    assert spy.entered and spy.exited, "tempfile.TemporaryDirectory must be entered AND exited (cleaned up)"
    assert calls, "analyze_with_ollama must be invoked"
    assert calls[0] == (["b64-frames"], "q?", None), "no audio -> transcript is None"


def test_analyze_video_with_audio(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")
    frame = tmp_path / "frame_000.jpg"
    frame.write_bytes(b"fake-jpg")

    spy = TempDirSpy(tmp_path)
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: [str(frame)])
    monkeypatch.setattr(m, "image_to_base64", lambda p: "b64")
    monkeypatch.setattr(m, "extract_audio", lambda vp, td: str(tmp_path / "audio.wav"))
    monkeypatch.setattr(m, "transcribe_audio", lambda p: "spoken transcript")

    calls = []
    monkeypatch.setattr(
        m, "analyze_with_ollama",
        lambda frames, question, transcript=None: calls.append(transcript) or "ANSWER",
    )

    result = asyncio.run(m.analyze_video(str(video), "q?", include_audio=True))
    assert result == "ANSWER"
    assert calls == ["spoken transcript"], "audio transcript must be forwarded to Ollama"
    assert spy.exited


def test_analyze_video_no_audio_stream(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")
    frame = tmp_path / "frame_000.jpg"
    frame.write_bytes(b"fake-jpg")

    spy = TempDirSpy(tmp_path)
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: [str(frame)])
    monkeypatch.setattr(m, "image_to_base64", lambda p: "b64")
    monkeypatch.setattr(m, "extract_audio", lambda vp, td: None)  # no audio stream

    calls = []
    monkeypatch.setattr(
        m, "analyze_with_ollama",
        lambda frames, question, transcript=None: calls.append(transcript) or "ANSWER",
    )

    assert asyncio.run(m.analyze_video(str(video), "q?", include_audio=True)) == "ANSWER"
    assert calls == [None]


def test_analyze_video_ffmpeg_failure_propagates(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")
    spy = TempDirSpy(tmp_path)
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames",
                        lambda vp, td: (_ for _ in ()).throw(RuntimeError("ffmpeg boom")))

    with pytest.raises(RuntimeError, match="ffmpeg boom"):
        asyncio.run(m.analyze_video(str(video), "q?"))


# --------------------------------------------------------------------------- #
# find_clip_files (pure logic, real filesystem)
# --------------------------------------------------------------------------- #
def test_find_clip_files_returns_mp4s_sorted(tmp_path):
    (tmp_path / "b_20261218.mp4").write_bytes(b"x")
    (tmp_path / "a_20261217.mp4").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignore me")

    clips = m.find_clip_files(str(tmp_path))
    assert [c["name"] for c in clips] == ["a_20261217.mp4", "b_20261218.mp4"]
    assert all({"path", "name", "size", "mtime"} <= set(c) for c in clips)


def test_find_clip_files_date_filter(tmp_path):
    (tmp_path / "a_20261217.mp4").write_bytes(b"x")
    (tmp_path / "b_20261218.mp4").write_bytes(b"x")

    clips = m.find_clip_files(str(tmp_path), "2026-12-17")
    assert [c["name"] for c in clips] == ["a_20261217.mp4"]

    clips = m.find_clip_files(str(tmp_path), "2026-12-19")
    assert clips == []


def test_find_clip_files_missing_folder_and_bad_date(tmp_path):
    assert m.find_clip_files(str(tmp_path / "nope")) == []
    # unparseable date -> no date filter applied, all mp4s returned
    (tmp_path / "x.mp4").write_bytes(b"x")
    assert len(m.find_clip_files(str(tmp_path), "not-a-date")) == 1


# --------------------------------------------------------------------------- #
# check_clips_by_date
# --------------------------------------------------------------------------- #
def test_check_clips_by_date_no_clips(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "find_clip_files", lambda folder, date: [])
    result = asyncio.run(m.check_clips_by_date("2026-12-17", "q", folder=str(tmp_path)))
    assert result == f"No clips found in {tmp_path} for date 2026-12-17"


def test_check_clips_by_date_happy_path(monkeypatch, tmp_path):
    clips = [
        {"path": "p1", "name": "a.mp4", "size": 100, "mtime": datetime.now()},
        {"path": "p2", "name": "b.mp4", "size": 200, "mtime": datetime.now()},
    ]
    monkeypatch.setattr(m, "find_clip_files", lambda folder, date: clips)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: ["f1"])
    monkeypatch.setattr(m, "image_to_base64", lambda p: "b64")

    answers = {}
    def fake_ollama(frames, question, transcript=None):
        answers[id(frames)] = f"answer-for-{frames}"
        return answers[id(frames)]
    monkeypatch.setattr(m, "analyze_with_ollama", fake_ollama)

    result = asyncio.run(m.check_clips_by_date("2026-12-17", "q", folder=str(tmp_path)))

    assert "a.mp4" in result and "b.mp4" in result
    assert "100 bytes" in result and "200 bytes" in result
    assert "answer-for-['b64']" in result


# --------------------------------------------------------------------------- #
# analyze_video_ocr (+ ocr_image)
# --------------------------------------------------------------------------- #
def test_analyze_video_ocr_file_not_found(tmp_path):
    missing = tmp_path / "nope.mp4"
    result = asyncio.run(m.analyze_video_ocr(str(missing), "plate"))
    assert result == f"Error: File not found: {missing}"


def test_analyze_video_ocr_no_text_detected(monkeypatch, tmp_path):
    frame = tmp_path / "frame_000.jpg"
    frame.write_bytes(b"jpg")
    (tmp_path / "v.mp4").write_bytes(b"fake-video")
    spy = TempDirSpy(tmp_path)
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: [str(frame)])
    monkeypatch.setattr(m, "ocr_image", lambda p: [])

    result = asyncio.run(m.analyze_video_ocr(str(tmp_path / "v.mp4"), "plate"))
    assert result == "No text detected in any frames."
    assert spy.exited


def test_analyze_video_ocr_formats_results(monkeypatch, tmp_path):
    frame = tmp_path / "frame_000.jpg"
    frame.write_bytes(b"jpg")
    (tmp_path / "v.mp4").write_bytes(b"fake-video")
    spy = TempDirSpy(tmp_path)
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: [str(frame)])
    monkeypatch.setattr(m, "ocr_image", lambda p: [
        {"text": "PLATE-123", "confidence": 0.9126, "bbox": [[1, 2], [3, 4]]},
    ])

    result = asyncio.run(m.analyze_video_ocr(str(tmp_path / "v.mp4"), "plate"))
    assert "frame_000.jpg: 'PLATE-123' (confidence: 0.9126)" in result
    assert spy.exited


def test_analyze_video_ocr_runs_while_frames_still_exist(monkeypatch, tmp_path):
    """Guards against frames being deleted before EasyOCR reads them."""
    (tmp_path / "v.mp4").write_bytes(b"fake-video")
    frame = tmp_path / "frame_000.jpg"
    frame.write_bytes(b"jpg")
    spy = TempDirSpy(tmp_path)  # destructive on exit, like real TemporaryDirectory
    monkeypatch.setattr(m.tempfile, "TemporaryDirectory", lambda: spy)
    monkeypatch.setattr(m, "extract_frames", lambda vp, td: [str(frame)])

    existed = []
    def fake_ocr(p):
        existed.append(os.path.exists(p))
        return [{"text": "T", "confidence": 0.5, "bbox": []}]
    monkeypatch.setattr(m, "ocr_image", fake_ocr)

    result = asyncio.run(m.analyze_video_ocr(str(tmp_path / "v.mp4"), "plate"))
    assert all(existed), "OCR must run while extracted frames still exist"
    assert "T" in result


def test_check_clips_by_date_does_not_bleed_frames_between_clips(monkeypatch, tmp_path):
    """Guards against stale frames from earlier clips contaminating later clips."""
    clip_a = tmp_path / "a.mp4"; clip_a.write_bytes(b"x")
    clip_b = tmp_path / "b.mp4"; clip_b.write_bytes(b"x")
    monkeypatch.setattr(m, "find_clip_files", lambda folder, date: [
        {"path": str(clip_a), "name": "a.mp4", "size": 1, "mtime": datetime.now()},
        {"path": str(clip_b), "name": "b.mp4", "size": 1, "mtime": datetime.now()},
    ])

    seen = []
    counter = [0]
    def fake_extract(vp, td):
        # mimic real ffmpeg: write a frame, then return every frame_*.jpg in td
        counter[0] += 1
        p = Path(td) / f"frame_{counter[0]:03d}.jpg"
        p.write_bytes(b"jpg")
        return sorted(str(x) for x in Path(td).glob("frame_*.jpg"))
    monkeypatch.setattr(m, "extract_frames", fake_extract)
    monkeypatch.setattr(m, "image_to_base64", lambda p: "b64")
    monkeypatch.setattr(m, "analyze_with_ollama", lambda f, q, t=None: seen.append(list(f)) or "ans")

    asyncio.run(m.check_clips_by_date("2026-12-17", "q", folder=str(tmp_path)))

    assert len(seen) == 2
    assert seen[0] == ["b64"], f"clip a should have exactly one frame: {seen[0]}"
    assert seen[1] == ["b64"], f"clip b contaminated by clip a frames: {seen[1]}"


def test_ocr_image_transformation(monkeypatch):
    """ocr_image must round confidence and serialize bboxes as [x, y] pairs."""
    fake_reader = types.SimpleNamespace(
        readtext=lambda img: [([[0, 0], [10, 0], [10, 10], [0, 10]], "HELLO", 0.8876)]
    )
    fake_easyocr = types.SimpleNamespace(Reader=lambda *a, **k: fake_reader)
    monkeypatch.setitem(sys.modules, "easyocr", fake_easyocr)

    out = m.ocr_image("any.jpg")
    assert out == [{
        "text": "HELLO",
        "confidence": 0.888,
        "bbox": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
    }]


# --------------------------------------------------------------------------- #
# extract_frames / extract_audio / transcribe_audio (orchestration, mocked ffmpeg)
# --------------------------------------------------------------------------- #
def test_extract_frames_ffmpeg_failure_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "_run_ffmpeg", lambda *a, **k: _fake_process(returncode=1, stderr="no such file"))
    with pytest.raises(RuntimeError, match="ffmpeg frame extraction failed"):
        m.extract_frames("vid.mp4", str(tmp_path))


def test_extract_audio_no_stream_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "_run_ffmpeg", lambda *a, **k: _fake_process(returncode=1))
    assert m.extract_audio("vid.mp4", str(tmp_path)) is None


def test_extract_audio_returns_wav_path_when_file_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "_run_ffmpeg", lambda *a, **k: _fake_process(returncode=0))
    (tmp_path / "audio.wav").write_bytes(b"wav")
    assert m.extract_audio("vid.mp4", str(tmp_path)) == str(tmp_path / "audio.wav")


def test_extract_audio_returns_none_when_wav_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "_run_ffmpeg", lambda *a, **k: _fake_process(returncode=0))
    assert m.extract_audio("vid.mp4", str(tmp_path)) is None


# --------------------------------------------------------------------------- #
# Real ffmpeg integration (ffmpeg is present on this host)
# --------------------------------------------------------------------------- #
def test_extract_frames_real_ffmpeg(tmp_path):
    video = tmp_path / "src.mp4"
    subprocess.run(
        [m.FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=1",
         "-frames:v", "1", str(video)],
        check=True, capture_output=True,
    )
    frames = m.extract_frames(str(video), str(tmp_path))
    assert len(frames) >= 1
    assert all(Path(f).exists() and f.startswith(str(tmp_path)) for f in frames)
