#!/usr/bin/env python3
"""Footage cleanup - deletes files older than RETENTION_DAYS from camera directories.

Run manually: python src/cleanup_footage.py
Or schedule via Windows Task Scheduler.
"""

import os
import sys
import logging
from datetime import datetime, timedelta

# --- Configuration ---
# Directories to clean (add/remove camera directories as needed)
FOOTAGE_DIRS = [
    r"D:\Reolink",
    r"D:\TP-Link",
]
RETENTION_DAYS = 7  # Delete files older than 7 days
LOG_DIR = r"D:\Reolink\logs"
LOG_FILE = os.path.join(LOG_DIR, "footage_cleanup.log")

# --- Logging ---
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("footage-cleanup")


def cleanup_directory(dirpath: str) -> tuple[int, int, int, int]:
    """Clean a single directory. Returns (deleted_files, deleted_dirs, errors, bytes_freed)."""
    deleted_files = 0
    deleted_dirs = 0
    errors = 0
    total_size_freed = 0

    if not os.path.isdir(dirpath):
        logger.warning(f"Directory not found, skipping: {dirpath}")
        return deleted_files, deleted_dirs, errors, total_size_freed

    cutoff = datetime.now() - timedelta(days=RETENTION_DAYS)
    cutoff_timestamp = cutoff.timestamp()

    logger.info(
        f"Cleaning {dirpath}: deleting files older than {RETENTION_DAYS} days (before {cutoff.strftime('%Y-%m-%d')})"
    )

    # Walk bottom-up so we can delete empty directories after files
    for root, dirs, files in os.walk(dirpath, topdown=False):
        for name in files:
            filepath = os.path.join(root, name)
            try:
                mtime = os.path.getmtime(filepath)
                if mtime < cutoff_timestamp:
                    size = os.path.getsize(filepath)
                    os.remove(filepath)
                    deleted_files += 1
                    total_size_freed += size
                    logger.info(
                        f"Deleted file: {filepath} ({size} bytes, "
                        f"modified {datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M})"
                    )
            except Exception as e:
                logger.error(f"Error deleting {filepath}: {e}")
                errors += 1

        # Remove empty directories (but not the root itself)
        for name in dirs:
            dir_path = os.path.join(root, name)
            if dir_path == dirpath:
                continue
            try:
                if not os.listdir(dir_path):  # empty directory
                    os.rmdir(dir_path)
                    deleted_dirs += 1
                    logger.info(f"Deleted empty directory: {dir_path}")
            except Exception as e:
                logger.error(f"Error removing directory {dir_path}: {e}")
                errors += 1

    return deleted_files, deleted_dirs, errors, total_size_freed


# --- Main ---
def cleanup() -> int:
    total_files = 0
    total_dirs = 0
    total_errors = 0
    total_size_freed = 0

    for d in FOOTAGE_DIRS:
        f, d_, e, s = cleanup_directory(d)
        total_files += f
        total_dirs += d_
        total_errors += e
        total_size_freed += s

    size_mb = total_size_freed / (1024 * 1024)
    logger.info(
        f"Cleanup complete: {total_files} files deleted, "
        f"{total_dirs} directories removed, "
        f"{size_mb:.2f} MB freed, {total_errors} errors"
    )
    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(cleanup())
