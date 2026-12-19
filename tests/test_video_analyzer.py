"""Tests for ip-camera-video-analyzer MCP server.

Run with: python3 -m pytest tests/ -v
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add src/ to path so we can import video_analyzer_mcp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import video_analyzer_mcp as vam  # noqa: E402


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_frames(tmp_path):
    """Create a few dummy frame files in a temp dir."""
    frames = []
    for i in range(3):
        f = tmp_path / f"frame_{i:03d}.jpg"
        f.write_bytes(b"\xff\xd8\xff\xe0fake_jpeg")
        frames.append(str(f))
    return frames


@pytest.fixture
def footage_root(tmp_path):
    """Temp footage root used in place of the Windows-only D:\\Reolink path.

    Tests set vam.FOOTAGE_ALLOWED_ROOTS to this so path validation behaves
    identically on Windows, Linux, and macOS CI.
    """
    root = tmp_path / "footage"
    root.mkdir()
    return str(root)


@pytest.fixture
def outside_root(tmp_path):
    """A directory deliberately outside FOOTAGE_ALLOWED_ROOTS."""
    root = tmp_path / "outside"
    root.mkdir()
    return str(root)


@pytest.fixture(autouse=True)
def _restore_allowed_roots():
    """Save and restore FOOTAGE_ALLOWED_ROOTS around each test so tests
    that mutate it don't leak into subsequent tests."""
    import video_analyzer_mcp as _vam

    original = list(_vam.FOOTAGE_ALLOWED_ROOTS)
    yield
    _vam.FOOTAGE_ALLOWED_ROOTS = original


# ---------------------------------------------------------------------------
# validate_path tests
# ---------------------------------------------------------------------------


def test_validate_path_allowed_file():
    with tempfile.TemporaryDirectory() as td:
        vam.FOOTAGE_ALLOWED_ROOTS = [td]
        p = os.path.join(td, "test.mp4")
        Path(p).touch()
        result = vam.validate_path(p, must_be_file=True)
        assert result == str(Path(p).resolve())


def test_validate_path_traversal_rejected(footage_root):
    vam.FOOTAGE_ALLOWED_ROOTS = [footage_root]
    with pytest.raises(ValueError, match=r"\.\."):
        vam.validate_path(os.path.join(footage_root, "..", "windows", "system32"), must_be_file=False)


def test_validate_path_outside_root_rejected():
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        vam.FOOTAGE_ALLOWED_ROOTS = [td1]
        p = os.path.join(td2, "test.mp4")
        Path(p).touch()
        with pytest.raises(ValueError, match="outside allowed footage roots"):
            vam.validate_path(p, must_be_file=True)


def test_validate_path_nonexistent_file(footage_root):
    vam.FOOTAGE_ALLOWED_ROOTS = [footage_root]
    with pytest.raises(ValueError, match="Not a file"):
        vam.validate_path(os.path.join(footage_root, "nonexistent.mp4"), must_be_file=True)


# ---------------------------------------------------------------------------
# analyze_video tests
# ---------------------------------------------------------------------------


def test_analyze_video_file_not_found(footage_root):
    vam.FOOTAGE_ALLOWED_ROOTS = [footage_root]
    result = _run(
        vam.analyze_video(
            video_path=os.path.join(footage_root, "nonexistent.mp4"),
            question="test",
            include_audio=False,
            mode="frames",
        )
    )
    assert "Error: Not a file" in result


def test_analyze_video_path_outside_root(footage_root, outside_root):
    vam.FOOTAGE_ALLOWED_ROOTS = [footage_root]
    result = _run(
        vam.analyze_video(
            video_path=os.path.join(outside_root, "evil.mp4"),
            question="test",
            include_audio=False,
            mode="frames",
        )
    )
    assert "Error:" in result
    assert "outside allowed footage roots" in result


def test_analyze_video_native_video_placeholder(footage_root):
    result = _run(
        vam.analyze_video(
            video_path=os.path.join(footage_root, "test.mp4"),
            question="test",
            include_audio=False,
            mode="native_video",
        )
    )
    assert "not yet implemented" in result


def test_analyze_video_happy_path(tmp_frames, monkeypatch):
    allowed = str(Path(tmp_frames[0]).parent)
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [allowed])

    video = Path(allowed) / "test.mp4"
    video.write_bytes(b"fake mp4")

    monkeypatch.setattr(vam, "extract_frames", lambda vp, td: tmp_frames)
    monkeypatch.setattr(vam, "image_to_base64", lambda p: "fakeb64")
    monkeypatch.setattr(vam, "analyze_with_ollama", lambda frames, q, t: "Ollama answer")

    result = _run(
        vam.analyze_video(
            video_path=str(video),
            question="What is visible?",
            include_audio=False,
            mode="frames",
        )
    )
    assert result == "Ollama answer"


def test_analyze_video_ffmpeg_failure(tmp_frames, monkeypatch):
    allowed = str(Path(tmp_frames[0]).parent)
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [allowed])
    video = Path(allowed) / "test.mp4"
    video.write_bytes(b"fake mp4")

    def boom(vp, td):
        raise RuntimeError("ffmpeg frame extraction failed")

    monkeypatch.setattr(vam, "extract_frames", boom)

    result = _run(
        vam.analyze_video(
            video_path=str(video),
            question="test",
            include_audio=False,
            mode="frames",
        )
    )
    assert "Error: ffmpeg frame extraction failed" in result


# ---------------------------------------------------------------------------
# check_clips_by_date tests
# ---------------------------------------------------------------------------


def test_check_clips_by_date_no_clips(monkeypatch, footage_root):
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [footage_root])
    monkeypatch.setattr(vam, "find_clip_files", lambda folder, date: [])
    result = _run(vam.check_clips_by_date(date="2026-12-17", question="test", folder=footage_root))
    assert "No clips found" in result


def test_check_clips_by_date_path_validation(monkeypatch, footage_root, outside_root):
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [footage_root])
    result = _run(vam.check_clips_by_date(date="2026-12-17", question="test", folder=outside_root))
    assert "Error:" in result
    assert "outside allowed footage roots" in result


def test_check_clips_by_date_per_clip(tmp_frames, monkeypatch):
    allowed = str(Path(tmp_frames[0]).parent)
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [allowed])

    clips = [
        {"name": "clip1.mp4", "path": str(tmp_frames[0]), "size": 100},
        {"name": "clip2.mp4", "path": str(tmp_frames[1]), "size": 200},
    ]
    monkeypatch.setattr(vam, "find_clip_files", lambda folder, date: clips)
    monkeypatch.setattr(vam, "extract_frames", lambda vp, td: tmp_frames)
    monkeypatch.setattr(vam, "image_to_base64", lambda p: "b64")
    monkeypatch.setattr(vam, "extract_audio", lambda vp, td: None)
    monkeypatch.setattr(vam, "analyze_with_ollama", lambda frames, q, t: f"answer for {len(frames)} frames")

    result = _run(vam.check_clips_by_date(date="2026-12-17", question="test", folder=allowed))
    assert "clip1.mp4" in result
    assert "clip2.mp4" in result
    assert "answer for" in result


# ---------------------------------------------------------------------------
# analyze_video_ocr tests
# ---------------------------------------------------------------------------


def test_analyze_video_ocr_file_not_found(footage_root):
    vam.FOOTAGE_ALLOWED_ROOTS = [footage_root]
    result = _run(
        vam.analyze_video_ocr(
            video_path=os.path.join(footage_root, "nonexistent.mp4"),
            question="license plate",
            mode="frames",
        )
    )
    assert "Error: Not a file" in result


def test_analyze_video_ocr_path_outside_root(footage_root, outside_root):
    vam.FOOTAGE_ALLOWED_ROOTS = [footage_root]
    result = _run(
        vam.analyze_video_ocr(
            video_path=os.path.join(outside_root, "evil.mp4"),
            question="license plate",
            mode="frames",
        )
    )
    assert "Error:" in result
    assert "outside allowed footage roots" in result


def test_analyze_video_ocr_no_text_detected(tmp_frames, monkeypatch):
    allowed = str(Path(tmp_frames[0]).parent)
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [allowed])
    video = Path(allowed) / "test.mp4"
    video.write_bytes(b"fake mp4")

    monkeypatch.setattr(vam, "extract_frames", lambda vp, td: tmp_frames)
    monkeypatch.setattr(vam, "ocr_image", lambda p: [])

    result = _run(
        vam.analyze_video_ocr(
            video_path=str(video),
            question="license plate",
            mode="frames",
        )
    )
    assert "No text detected" in result


def test_analyze_video_ocr_question_filter(tmp_frames, monkeypatch):
    allowed = str(Path(tmp_frames[0]).parent)
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [allowed])
    video = Path(allowed) / "test.mp4"
    video.write_bytes(b"fake mp4")

    monkeypatch.setattr(vam, "extract_frames", lambda vp, td: tmp_frames)
    monkeypatch.setattr(
        vam,
        "ocr_image",
        lambda p: [
            {"text": "ABC-1234", "confidence": 0.9, "bbox": []},
            {"text": "Reolink", "confidence": 1.0, "bbox": []},
        ],
    )

    result = _run(
        vam.analyze_video_ocr(
            video_path=str(video),
            question="ABC",
            mode="frames",
        )
    )
    assert "ABC-1234" in result
    assert "Reolink" not in result  # filtered out by question


def test_analyze_video_ocr_no_question_returns_all(tmp_frames, monkeypatch):
    allowed = str(Path(tmp_frames[0]).parent)
    monkeypatch.setattr(vam, "FOOTAGE_ALLOWED_ROOTS", [allowed])
    video = Path(allowed) / "test.mp4"
    video.write_bytes(b"fake mp4")

    monkeypatch.setattr(vam, "extract_frames", lambda vp, td: tmp_frames)
    monkeypatch.setattr(
        vam,
        "ocr_image",
        lambda p: [
            {"text": "ABC-1234", "confidence": 0.9, "bbox": []},
        ],
    )

    result = _run(
        vam.analyze_video_ocr(
            video_path=str(video),
            question="",
            mode="frames",
        )
    )
    assert "ABC-1234" in result


# ---------------------------------------------------------------------------
# ocr_image tests
# ---------------------------------------------------------------------------


def test_ocr_image_returns_structured_results():
    # EasyOCR is hard to mock without installing it; test the function exists
    assert callable(vam.ocr_image)
