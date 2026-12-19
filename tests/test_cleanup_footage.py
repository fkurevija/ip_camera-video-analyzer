"""Tests for src/cleanup_footage.py"""

import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cleanup_footage as cf  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_dirs():
    """Create temp dirs mimicking Reolink and TP-Link camera directories."""
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        yield td1, td2


@pytest.fixture
def old_file(tmp_dirs):
    """Create a file with an old mtime (8 days ago)."""
    td1, _ = tmp_dirs
    p = os.path.join(td1, "old_clip.mp4")
    Path(p).write_bytes(b"x" * 100)
    old_time = (datetime.now() - timedelta(days=8)).timestamp()
    os.utime(p, (old_time, old_time))
    return p


@pytest.fixture
def new_file(tmp_dirs):
    """Create a file with a recent mtime (1 day ago)."""
    td1, _ = tmp_dirs
    p = os.path.join(td1, "new_clip.mp4")
    Path(p).write_bytes(b"y" * 200)
    new_time = (datetime.now() - timedelta(days=1)).timestamp()
    os.utime(p, (new_time, new_time))
    return p


# ---------------------------------------------------------------------------
# cleanup_directory tests
# ---------------------------------------------------------------------------


def test_cleanup_directory_deletes_old_file(tmp_dirs, old_file):
    td1, _ = tmp_dirs
    cf.FOOTAGE_DIRS = [td1]
    cf.RETENTION_DAYS = 7

    deleted, dirs, errors, size = cf.cleanup_directory(td1)

    assert deleted == 1
    assert not os.path.exists(old_file)
    assert errors == 0


def test_cleanup_directory_keeps_new_file(tmp_dirs, old_file, new_file):
    td1, _ = tmp_dirs
    cf.FOOTAGE_DIRS = [td1]
    cf.RETENTION_DAYS = 7

    cf.cleanup_directory(td1)

    assert os.path.exists(new_file)


def test_cleanup_directory_nonexistent_dir(tmp_path):
    deleted, dirs, errors, size = cf.cleanup_directory(os.path.join(tmp_path, "does", "not", "exist"))
    assert deleted == 0
    assert errors == 0


def test_cleanup_directory_errors_counted(tmp_dirs, monkeypatch):
    td1, _ = tmp_dirs
    cf.FOOTAGE_DIRS = [td1]

    # Make os.remove raise
    real_remove = os.remove

    def boom(path, *a, **k):
        if "old" in path:
            raise PermissionError("denied")
        return real_remove(path, *a, **k)

    monkeypatch.setattr(os, "remove", boom)

    # Create an old file
    p = os.path.join(td1, "old_clip.mp4")
    Path(p).write_bytes(b"x")
    old_time = (datetime.now() - timedelta(days=8)).timestamp()
    os.utime(p, (old_time, old_time))

    deleted, dirs, errors, size = cf.cleanup_directory(td1)
    assert errors == 1


# ---------------------------------------------------------------------------
# cleanup() tests
# ---------------------------------------------------------------------------


def test_cleanup_aggregates_multiple_dirs(tmp_dirs):
    td1, td2 = tmp_dirs
    cf.FOOTAGE_DIRS = [td1, td2]
    cf.RETENTION_DAYS = 7

    # Old file in td1
    p1 = os.path.join(td1, "old1.mp4")
    Path(p1).write_bytes(b"x")
    old_time = (datetime.now() - timedelta(days=8)).timestamp()
    os.utime(p1, (old_time, old_time))

    # Old file in td2
    p2 = os.path.join(td2, "old2.mp4")
    Path(p2).write_bytes(b"y")
    os.utime(p2, (old_time, old_time))

    rc = cf.cleanup()
    assert rc == 0
    assert not os.path.exists(p1)
    assert not os.path.exists(p2)


# ---------------------------------------------------------------------------
# Path / config tests
# ---------------------------------------------------------------------------


def test_cleanup_logging_configured():
    # Importing the module configures logging; just verify logger exists
    assert cf.logger is not None
