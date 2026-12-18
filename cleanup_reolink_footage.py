#!/usr/bin/env python3
"""Reolink footage cleanup - deletes files older than RETENTION_DAYS.

Run manually: python cleanup_reolink_footage.py
Or schedule via Windows Task Scheduler.
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

# --- Configuration ---
REOLINK_DIR = r"D:\Reolink"
RETENTION_DAYS = 7  # Delete files older than 7 days
LOG_DIR = os.path.join(REOLINK_DIR, "logs")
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
logger = logging.getLogger("reolink-cleanup")

# --- Cleanup ---
def cleanup():
    cutoff = datetime.now() - timedelta(days=RETENTION_DAYS)
    cutoff_timestamp = cutoff.timestamp()

    deleted_files = 0
    deleted_dirs = 0
    errors = 0
    total_size_freed = 0

    if not os.path.isdir(REOLINK_DIR):
        logger.error(f"Reolink directory not found: {REOLINK_DIR}")
        return 1

    logger.info(f"Starting cleanup: deleting files older than {RETENTION_DAYS} days "
                f"(before {cutoff.strftime('%Y-%m-%d')})")

    # Walk bottom-up so we can delete empty directories after files
    for root, dirs, files in os.walk(REOLINK_DIR, topdown=False):
        for name in files:
            filepath = os.path.join(root, name)
            try:
                mtime = os.path.getmtime(filepath)
                if mtime < cutoff_timestamp:
                    size = os.path.getsize(filepath)
                    os.remove(filepath)
                    deleted_files += 1
                    total_size_freed += size
                    logger.info(f"Deleted file: {filepath} ({size} bytes, "
                                f"modified {datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M})")
            except Exception as e:
                logger.error(f"Error deleting {filepath}: {e}")
                errors += 1

        # Remove empty directories (but not the root itself)
        for name in dirs:
            dirpath = os.path.join(root, name)
            if dirpath == REOLINK_DIR:
                continue
            try:
                if not os.listdir(dirpath):  # empty directory
                    os.rmdir(dirpath)
                    deleted_dirs += 1
                    logger.info(f"Deleted empty directory: {dirpath}")
            except Exception as e:
                logger.error(f"Error removing directory {dirpath}: {e}")
                errors += 1

    size_mb = total_size_freed / (1024 * 1024)
    logger.info(f"Cleanup complete: {deleted_files} files deleted, "
                f"{deleted_dirs} directories removed, "
                f"{size_mb:.2f} MB freed, {errors} errors")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(cleanup())
