"""
document_ingestion.py — Task 3
Handles uploading and parsing of enterprise documents:
PDF, TXT, CSV, Excel (.xlsx/.xls), and DOCX.
"""

import logging
from pathlib import Path
from typing import List

import pandas as pd
import docx2txt
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader

from src.config import ALLOWED_EXTENSIONS, MAX_FILE_MB

logger = logging.getLogger(__name__)


def validate_file(file_path: str) -> None:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise ValueError(f"File size {size_mb:.1f} MB exceeds limit of {MAX_FILE_MB} MB.")


def load_document(file_path: str) -> List[Document]:
    """Load a document and return a list of LangChain Documents."""
    validate_file(file_path)
    path = Path(file_path)
    ext  = path.suffix.lower()
    logger.info("Loading document: %s (type=%s)", path.name, ext)

    if ext == ".pdf":
        return _load_pdf(file_path)
    elif ext == ".txt":
        return _load_txt(file_path)
    elif ext == ".csv":
        return _load_csv(file_path)
    elif ext in {".xlsx", ".xls"}:
        return _load_excel(file_path)
    elif ext == ".docx":
        return _load_docx(file_path)
    else:
        raise ValueError(f"No loader for extension: {ext}")


def _load_pdf(file_path: str) -> List[Document]:
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    for doc in docs:
        doc.metadata.setdefault("source", file_path)
        doc.metadata["file_type"] = "pdf"
    return docs


def _load_txt(file_path: str) -> List[Document]:
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata["file_type"] = "txt"
    return docs


def _load_csv(file_path: str) -> List[Document]:
    try:
        loader = CSVLoader(file_path=file_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["file_type"] = "csv"
        return docs
    except Exception:
        df = pd.read_csv(file_path)
        text = df.to_string(index=False)
        return [Document(page_content=text, metadata={"source": file_path, "file_type": "csv"})]


def _load_excel(file_path: str) -> List[Document]:
    docs = []
    xl = pd.ExcelFile(file_path)
    for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name)
        text = f"Sheet: {sheet_name}\n\n{df.to_string(index=False)}"
        docs.append(Document(
            page_content=text,
            metadata={"source": file_path, "file_type": "excel", "sheet": sheet_name},
        ))
    return docs


def _load_docx(file_path: str) -> List[Document]:
    """Extract text from .docx using docx2txt (no unstructured dependency)."""
    text = docx2txt.process(file_path)
    return [Document(
        page_content=text or "",
        metadata={"source": file_path, "file_type": "docx"},
    )]
