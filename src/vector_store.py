import logging
import os
import time
from typing import List
import chromadb
from google import genai
from google.genai import types
from langchain_core.documents import Document
from src.config import GOOGLE_API_KEY, VECTORSTORE_PATH, EMBEDDING_MODEL

logger = logging.getLogger(__name__)
_client = None
_genai_client = None

def _get_genai():
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    return _genai_client

def _embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Embed all texts in a single batched API call with retry on 429."""
    client = _get_genai()
    for attempt in range(5):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [e.values for e in result.embeddings]
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait = 15 * (2 ** attempt)  # 15s, 30s, 60s, 120s, 240s
                logger.warning("Rate limited on embed (attempt %d/5). Retrying in %ds…", attempt + 1, wait)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Embedding failed after 5 retries due to rate limiting.")

def _get_client():
    global _client
    if _client is None:
        os.makedirs(VECTORSTORE_PATH, exist_ok=True)
        _client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
        logger.info("Vector store loaded from %s", VECTORSTORE_PATH)
    return _client

def _get_collection():
    return _get_client().get_or_create_collection(name="enterprise_docs", metadata={"hnsw:space": "cosine"})

def add_documents(chunks: List[Document]) -> int:
    if not chunks:
        return 0
    collection = _get_collection()
    texts = [c.page_content for c in chunks]
    embeddings = _embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
    ids = [f"{c.metadata.get('source','x')}::chunk::{i}" for i, c in enumerate(chunks)]
    metadatas = [{k: str(v) for k, v in c.metadata.items()} for c in chunks]
    collection.upsert(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)
    logger.info("Added %d chunks to vector store.", len(chunks))
    return len(chunks)

def similarity_search(query: str, k: int = 5, score_threshold: float = 0.0) -> List[Document]:
    try:
        collection = _get_collection()
        count = collection.count()
        if count == 0:
            return []
        query_emb = _embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        results = collection.query(query_embeddings=[query_emb], n_results=min(k, count), include=["documents","metadatas"])
        docs = []
        if results and results["documents"]:
            for text, meta in zip(results["documents"][0], results["metadatas"][0]):
                docs.append(Document(page_content=text, metadata=meta or {}))
        logger.info("similarity_search returned %d docs", len(docs))
        return docs
    except Exception as exc:
        logger.error("similarity_search failed: %s", exc)
        return []

def reset_vectorstore() -> None:
    global _client
    try:
        _get_client().delete_collection("enterprise_docs")
    except Exception:
        pass
    _client = None
    logger.info("Vector store reset.")

def document_count() -> int:
    try:
        return _get_collection().count()
    except Exception:
        return 0
