"""Unit tests for cleanup_footage.py (runnable offline; uses tmp_path, not D:)."""
from datetime import datetime, timedelta
import os

import cleanup_footage as m


class FixedDateTime(datetime):
    """Deterministic stand-in for datetime so cleanup cutoff is fixed."""
    FIXED = datetime(2026, 12, 18, 12, 0, 0)

    @classmethod
    def now(cls, tz=None):
        return cls.FIXED


def _set_mtime(path, days_ago):
    dt = datetime.now() - timedelta(days=days_ago)
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


# --------------------------------------------------------------------------- #
# cleanup_directory
# --------------------------------------------------------------------------- #
def test_cleanup_directory_missing_dir(tmp_path):
    assert m.cleanup_directory(str(tmp_path / "does-not-exist")) == (0, 0, 0, 0)


def test_cleanup_directory_deletes_old_files_keeps_recent(tmp_path):
    old = tmp_path / "old.mp4"
    old.write_bytes(b"x")
    _set_mtime(old, 8)  # older than RETENTION_DAYS (7) -> deleted

    recent = tmp_path / "recent.mp4"
    recent.write_bytes(b"x")
    _set_mtime(recent, 1)  # within retention -> kept

    deleted, deleted_dirs, errors, freed = m.cleanup_directory(str(tmp_path))

    assert deleted == 1
    assert deleted_dirs == 0
    assert errors == 0
    assert freed >= 0
    assert not old.exists()
    assert recent.exists()


def test_cleanup_directory_removes_empty_subdirs_keeps_root(tmp_path):
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    (tmp_path / "keep.txt").write_bytes(b"x")

    deleted, deleted_dirs, errors, freed = m.cleanup_directory(str(tmp_path))

    assert deleted == 0
    assert errors == 0
    assert deleted_dirs == 3  # c, b, a removed
    assert not nested.exists()
    assert not (tmp_path / "a").exists()
    assert (tmp_path / "keep.txt").exists()
    assert os.path.isdir(tmp_path)  # root itself is never removed


def test_cleanup_directory_counts_errors(monkeypatch, tmp_path):
    f = tmp_path / "file.txt"
    f.write_bytes(b"x")
    _set_mtime(f, 8)

    def boom(path):
        raise OSError("denied")
    monkeypatch.setattr(os, "remove", boom)

    deleted, deleted_dirs, errors, freed = m.cleanup_directory(str(tmp_path))
    assert deleted == 0
    assert errors == 1
    assert f.exists()  # not removed because deletion failed


def test_cleanup_directory_cutoff_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "datetime", FixedDateTime)
    cutoff = FixedDateTime.FIXED - timedelta(days=m.RETENTION_DAYS)  # 2026-12-11 12:00

    exactly = tmp_path / "exactly.mp4"
    exactly.write_bytes(b"x")
    os.utime(exactly, (cutoff.timestamp(), cutoff.timestamp()))  # mtime == cutoff -> kept

    older = tmp_path / "older.mp4"
    older.write_bytes(b"x")
    os.utime(older, (cutoff.timestamp() - 1, cutoff.timestamp() - 1))  # 1s older -> deleted

    deleted, _, errors, _ = m.cleanup_directory(str(tmp_path))
    assert deleted == 1
    assert errors == 0
    assert not older.exists()
    assert exactly.exists()


# --------------------------------------------------------------------------- #
# cleanup() aggregation
# --------------------------------------------------------------------------- #
def test_cleanup_aggregation_and_exit_code(monkeypatch):
    calls = []
    def fake(dirpath):
        calls.append(dirpath)
        return (1, 0, 0, 1024)
    monkeypatch.setattr(m, "cleanup_directory", fake)
    monkeypatch.setattr(m, "FOOTAGE_DIRS", ["dir-a", "dir-b"])

    code = m.cleanup()
    assert calls == ["dir-a", "dir-b"]
    assert code == 0  # no errors


def test_cleanup_exit_code_nonzero_on_errors(monkeypatch):
    monkeypatch.setattr(m, "cleanup_directory", lambda d: (0, 0, 1, 0))
    monkeypatch.setattr(m, "FOOTAGE_DIRS", ["dir-a"])
    assert m.cleanup() == 1
