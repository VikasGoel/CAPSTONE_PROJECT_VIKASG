"""
utils.py — Shared helper utilities.
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Optional

from src.config import UPLOAD_FOLDER

logger = logging.getLogger(__name__)


def save_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """
    Save raw bytes to the UPLOAD_FOLDER and return the full path.
    Creates the folder if it doesn't exist.
    """
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    dest = os.path.join(UPLOAD_FOLDER, filename)
    with open(dest, "wb") as f:
        f.write(file_bytes)
    logger.info("Saved uploaded file: %s", dest)
    return dest


def get_file_icon(extension: str) -> str:
    """Return an emoji icon for common file types."""
    icons = {
        ".pdf"  : "📄",
        ".txt"  : "📝",
        ".csv"  : "📊",
        ".xlsx" : "📗",
        ".xls"  : "📗",
        ".docx" : "📘",
    }
    return icons.get(extension.lower(), "📁")


def human_readable_size(num_bytes: int) -> str:
    """Convert bytes to a human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
