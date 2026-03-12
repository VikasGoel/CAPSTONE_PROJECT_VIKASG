"""
config.py — Centralized configuration loader.
Reads settings from .env and exposes them as typed constants.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Google / Gemini ──────────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL: str   = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")

# ── Vector Store ─────────────────────────────────────────────────────────────
VECTORSTORE_PATH: str = os.getenv("VECTORSTORE_PATH", "./vectorstore")
CHUNK_SIZE: int       = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int    = int(os.getenv("CHUNK_OVERLAP", "200"))

# ── File Handling ─────────────────────────────────────────────────────────────
UPLOAD_FOLDER: str   = os.getenv("UPLOAD_FOLDER", "./uploads")
MAX_FILE_MB: int     = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".csv", ".xlsx", ".xls", ".docx"}

# ── Safety ───────────────────────────────────────────────────────────────────
MAX_QUERY_LENGTH: int = 2000
MAX_RETRIES: int      = 3

def validate_config() -> None:
    """Raise an informative error if critical settings are missing."""
    if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your_google_api_key_here":
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. "
            "Copy .env.example → .env and add your key from "
            "https://aistudio.google.com/app/apikey"
        )
