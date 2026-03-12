"""
text_processing.py — Task 4
Splits raw Document text into overlapping chunks suitable for embedding
and semantic retrieval.
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split a list of Documents into smaller, overlapping chunks.

    Strategy
    --------
    RecursiveCharacterTextSplitter tries to split on paragraph → sentence →
    word boundaries in that priority order, keeping semantic units intact as
    much as possible.

    Parameters
    ----------
    documents : list of LangChain Document objects (from document_ingestion)

    Returns
    -------
    list of chunked Document objects, each inheriting the parent's metadata
    plus a ``chunk_index`` field.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # Tag every chunk with its index so we can trace it back if needed
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    logger.info(
        "Chunked %d document(s) into %d chunks "
        "(size=%d, overlap=%d)",
        len(documents), len(chunks), CHUNK_SIZE, CHUNK_OVERLAP,
    )
    return chunks


def clean_text(text: str) -> str:
    """
    Light-weight text cleaning: normalise whitespace and strip
    control characters that can confuse embeddings.
    """
    import re
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
