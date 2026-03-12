import logging
import time
from typing import Dict, List
from google import genai
from langchain_core.documents import Document
from src.config import GOOGLE_API_KEY, GEMINI_MODEL
from src.vector_store import similarity_search

logger = logging.getLogger(__name__)
_genai_client = None

def _get_client():
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    return _genai_client

RAG_PROMPT = """You are an AI assistant. Answer ONLY using the context below.
If the answer is not in the context, say so clearly. Cite the source filename.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

def build_context(docs: List[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        ref = src + (f", page {page}" if page else "")
        parts.append(f"[{i}] Source: {ref}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)

def query_rag(question: str, k: int = 5) -> Dict:
    docs = similarity_search(question, k=k)
    if not docs:
        return {"answer": "No documents indexed yet. Please upload documents first.", "sources": [], "context": ""}
    context = build_context(docs)
    prompt = RAG_PROMPT.format(context=context, question=question)
    answer = f"Error generating answer."
    for attempt in range(5):
        try:
            client = _get_client()
            response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            answer = response.text
            break
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait = 15 * (2 ** attempt)
                logger.warning("Rate limited on generate (attempt %d/5). Retrying in %ds…", attempt + 1, wait)
                time.sleep(wait)
            else:
                logger.error("LLM generation failed: %s", exc)
                answer = f"Error generating answer: {exc}"
                break
    else:
        logger.error("LLM generation failed after 5 retries due to rate limiting.")
        answer = "Error: Rate limit exceeded. Please try again later."
    sources = []
    seen = set()
    for doc in docs:
        src = doc.metadata.get("source", "Unknown")
        if src not in seen:
            seen.add(src)
            sources.append({"source": src, "file_type": doc.metadata.get("file_type",""), "page": doc.metadata.get("page","")})
    return {"answer": answer, "sources": sources, "context": context}
