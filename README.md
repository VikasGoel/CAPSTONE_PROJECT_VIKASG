# Enterprise DocBot — Generative AI & ML Capstone Project

> **Powered by:** Google Gemini · LangChain · ChromaDB · Streamlit

---

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Agent Roles](#agent-roles)
4. [Project Structure](#project-structure)
5. [System Setup](#system-setup)
6. [Configuration Reference](#configuration-reference)
7. [Running the Application](#running-the-application)
8. [Usage Guide](#usage-guide)
9. [Deployment](#deployment)
10. [Limitations & Challenges](#limitations--challenges)

---

## Overview

**Enterprise DocBot** is a Retrieval-Augmented Generation (RAG) application that lets users upload enterprise documents and ask natural language questions. The system retrieves the most relevant passages from the uploaded documents, then uses a large language model to generate grounded, cited answers.

**Supported document formats:** PDF · TXT · CSV · Excel (.xlsx / .xls) · DOCX

The application supports two query modes:

| Mode | Description | API Calls per Query |
|------|-------------|-------------------|
| **Direct RAG** | Fast single-step: embed → retrieve → generate | 2 |
| **Agentic AI** | Multi-step: Planner → Retriever → Drafter → Validator | 4–6 |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Streamlit UI  (app.py)                      │
│                                                                     │
│   ┌─────────────────────┐        ┌───────────────────────────────┐  │
│   │   Sidebar:           │        │   Main Panel:                 │  │
│   │   • File Upload      │        │   • Chat History              │  │
│   │   • Index Documents  │        │   • Query Input               │  │
│   │   • Mode Toggle      │        │   • Sources / Agent Steps     │  │
│   │   • Reset KB         │        │                               │  │
│   └──────────┬──────────┘        └──────────────┬────────────────┘  │
└──────────────┼────────────────────────────────── ┼──────────────────┘
               │                                   │
               ▼                                   ▼
┌──────────────────────────┐      ┌────────────────────────────────┐
│   INGESTION PIPELINE     │      │   QUERY PIPELINE               │
│                          │      │                                │
│  document_ingestion.py   │      │  safety.py                     │
│  (load by file type)     │      │  (validate + sanitise input)   │
│           │              │      │            │                   │
│           ▼              │      │            ▼                   │
│  text_processing.py      │      │  rag_pipeline.py  ─── OR ───  │
│  (chunk 1000/200 chars)  │      │  agents.py                     │
│           │              │      │  (Orchestrator)                │
│           ▼              │      │            │                   │
│  vector_store.py         │◄─────┤            │                   │
│  (embed + store)         │      │  vector_store.py               │
│  ChromaDB on disk        │─────►│  (similarity search)           │
└──────────────────────────┘      │            │                   │
                                  │            ▼                   │
                                  │  Google Gemini LLM             │
                                  │  (generate_content)            │
                                  └────────────────────────────────┘
```

### Data Flow

**Ingestion (one-time per document):**

```
Upload file
    │
    ▼
Save to ./uploads/
    │
    ▼
Load & parse text
(PyPDFLoader / TextLoader / CSVLoader / pandas / docx2txt)
    │
    ▼
Split into chunks
(RecursiveCharacterTextSplitter: 1000 chars, 200 overlap)
    │
    ▼
Embed all chunks in one batched API call
(models/gemini-embedding-001)
    │
    ▼
Upsert into ChromaDB
(./vectorstore/ — persistent across restarts)
```

**Query (per user question):**

```
User question
    │
    ▼
Validate & sanitise (safety.py)
    │
    ├── Direct RAG ─────────────────────────────────────────────────────┐
    │   Embed question (1 API call)                                     │
    │   Cosine similarity search → top-k chunks                        │
    │   Build context string                                            │
    │   Gemini generate_content (1 API call) → answer + sources        │
    │                                                                   │
    └── Agentic Mode ───────────────────────────────────────────────────┘
        PlannerAgent: decompose into 2–4 sub-queries (1 API call)
        RetrieverAgent: similarity_search per sub-query (1 embed call each)
        DrafterAgent: Gemini generate_content on aggregated context (1 API call)
        ValidatorAgent: hallucination check + grounding (1 API call)
        → final answer + plan + agent_steps metadata
```

---

## Agent Roles

The agentic pipeline in [src/agents.py](src/agents.py) consists of four components coordinated by the `AgentOrchestrator`.

### PlannerAgent

| Property | Detail |
|----------|--------|
| **Input** | Raw user question |
| **Output** | 2–4 targeted sub-queries (numbered list) |
| **LLM call** | 1× `generate_content` |
| **Purpose** | Decompose complex questions into simpler search queries to improve retrieval coverage |

The planner instructs Gemini to return only a numbered list of sub-queries. The output is parsed line-by-line, stripping numbering prefixes.

### RetrieverAgent

| Property | Detail |
|----------|--------|
| **Input** | One sub-query string |
| **Output** | Formatted context string (chunk text + source metadata) |
| **LLM call** | 1× `embed_content` per sub-query |
| **Purpose** | Embed each sub-query and fetch the top-5 most similar document chunks from ChromaDB |

The retriever does **not** call the generation model — it only performs vector similarity search. Context blocks from all sub-queries are concatenated before drafting.

### DrafterAgent (inline in Orchestrator)

| Property | Detail |
|----------|--------|
| **Input** | Aggregated context + original question |
| **Output** | Draft answer with source citations |
| **LLM call** | 1× `generate_content` |
| **Purpose** | Generate a first-pass answer grounded strictly in the retrieved context |

If retrieval returns no results, the orchestrator falls back to a direct similarity search on the original question before drafting.

### ValidatorAgent

| Property | Detail |
|----------|--------|
| **Input** | Question + context + draft answer |
| **Output** | Final answer prefixed with `✅ Validated` or `⚠️ Corrected` |
| **LLM call** | 1× `generate_content` |
| **Purpose** | Check whether the draft is grounded in the retrieved context, correct hallucinations, and ensure citations are accurate |

On failure (e.g., rate limit), the validator returns the original draft unchanged rather than raising an error.

### AgentOrchestrator

Coordinates the full pipeline and returns a single result dictionary containing:
- `answer` — final validated answer
- `plan` — list of sub-queries from the Planner
- `context` — aggregated retrieved text
- `agent_steps` — list of `{stage, output}` dicts for UI display

---

## Project Structure

```
CAPSTONE_PROJECT_VIKASG/
├── app.py                        # Streamlit UI — entry point
├── requirements.txt              # Python dependencies
├── .env                          # Active config (not committed to git)
├── .env.example                  # Config template
├── .gitignore
├── README.md                     # This file
│
├── src/
│   ├── __init__.py
│   ├── config.py                 # Settings loader from .env
│   ├── document_ingestion.py     # Multi-format document parsers
│   ├── text_processing.py        # RecursiveCharacterTextSplitter wrapper
│   ├── vector_store.py           # ChromaDB client + Google Embeddings
│   ├── rag_pipeline.py           # Direct RAG query chain
│   ├── agents.py                 # Planner / Retriever / Validator / Orchestrator
│   ├── safety.py                 # Input validation, output guardrails
│   └── utils.py                  # Logging, file I/O, helper utilities
│
├── sample_docs/
│   └── sample_report.txt         # Test document (Acme Corp Q3 2024 report)
│
├── uploads/                      # Runtime — user-uploaded files saved here
└── vectorstore/                  # Runtime — ChromaDB persistent vector index
```

### Module Responsibilities

| Module | Task | Key Dependencies |
|--------|------|-----------------|
| `config.py` | Load and validate `.env` settings | `python-dotenv` |
| `document_ingestion.py` | Parse files into LangChain `Document` objects | `pypdf`, `pandas`, `docx2txt`, LangChain loaders |
| `text_processing.py` | Split documents into overlapping chunks | `langchain.text_splitter` |
| `vector_store.py` | Embed chunks and store/query ChromaDB | `chromadb`, `google-genai` |
| `rag_pipeline.py` | Single-step RAG: retrieve + generate | `vector_store`, `google-genai` |
| `agents.py` | Multi-agent orchestration | `rag_pipeline`, `vector_store`, `google-genai` |
| `safety.py` | Validate queries, check output quality | — |
| `utils.py` | Logging setup, file save, icons | — |
| `app.py` | Streamlit UI, session state, chat interface | All of the above |

---

## System Setup

### Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10 or 3.11 | 3.12+ may have dependency conflicts |
| Google API Key | — | From [AI Studio](https://aistudio.google.com/app/apikey) |
| Google Cloud Project with billing | — | Required for production quota |
| VS Code | Latest | Recommended IDE |

### Step 1 — Open the Project

1. Open VS Code.
2. **File → Open Folder** → select the `CAPSTONE_PROJECT_VIKASG` folder.

### Step 2 — Create a Virtual Environment

Open the integrated terminal (`Ctrl+\``) and run:

```bash
# Create virtual environment
python -m venv .venv

# Activate — Windows
.venv\Scripts\activate

# Activate — macOS / Linux
source .venv/bin/activate
```

VS Code will detect `.venv` and prompt you to set it as the interpreter — click **Yes**.

### Step 3 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install google-genai        # Required: newer SDK used by the codebase
```

> **Note:** `requirements.txt` lists `google-generativeai` (old SDK) but the source code uses the newer `google-genai` package (`from google import genai`). Install both or replace `google-generativeai` with `google-genai` in requirements.txt.

### Step 4 — Configure Environment Variables

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` and set your API key:

```env
GOOGLE_API_KEY=AIzaSy...your_actual_key_here
GEMINI_MODEL=gemini-2.5-flash-lite-preview-09-2025
EMBEDDING_MODEL=models/gemini-embedding-001
```

### Step 5 — Verify Available Models

Because Gemini model availability varies by API key and region, verify which models your key can access before running:

```bash
python -c "
from google import genai
import os; from dotenv import load_dotenv; load_dotenv()
client = genai.Client(api_key=os.getenv('GOOGLE_API_KEY'))
for m in client.models.list():
    if 'generateContent' in (m.supported_actions or []):
        print(m.name)
"
```

Update `GEMINI_MODEL` in `.env` to match one of the printed model names (strip the `models/` prefix).

### Step 6 — Select Python Interpreter in VS Code

Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.

---

## Configuration Reference

All settings are loaded from `.env` by `src/config.py`.

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | *(required)* | Google AI API key |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite-preview-09-2025` | Generation model name |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model name |
| `VECTORSTORE_PATH` | `./vectorstore` | ChromaDB storage directory |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap characters between chunks |
| `UPLOAD_FOLDER` | `./uploads` | Directory for uploaded files |
| `MAX_FILE_SIZE_MB` | `50` | Max upload size in MB |

---

## Running the Application

```bash
streamlit run app.py
```

The browser opens automatically at **http://localhost:8501**.

To run on a specific port:

```bash
streamlit run app.py --server.port 8080
```

---

## Usage Guide

1. **Upload documents** — Use the sidebar file uploader (PDF, TXT, CSV, Excel, DOCX).
2. **Click "Index Documents"** — Files are parsed, chunked, embedded, and stored in ChromaDB. A progress bar shows per-file status.
3. **Choose a mode** — Use the sidebar toggle:
   - **Off** (Direct RAG) — faster, 2 API calls per query
   - **On** (Agentic AI) — slower but more thorough, 4–6 API calls per query
4. **Ask a question** — Type in the chat input at the bottom of the main panel.
5. **Review the answer** — The assistant response includes cited sources.
6. **Expand "Sources"** — See which document(s) and pages were used.
7. **Expand "Agent Plan"** — See the sub-queries the Planner generated (Agentic mode only).
8. **Expand "Agent Pipeline Steps"** — See each stage's output (Agentic mode only).
9. **Clear the knowledge base** — Use the sidebar "Clear Knowledge Base" button to reset ChromaDB and start fresh.

### Sample Questions (for `sample_report.txt`)

- "What was Acme's total revenue in Q3 2024?"
- "Which region had the highest growth?"
- "What are the key risks mentioned in the report?"
- "What is the Q4 2024 revenue guidance?"

---

## Deployment

### Local (Development)

```bash
streamlit run app.py
```

### Streamlit Community Cloud

1. Push the project to a **public or private GitHub repository** (ensure `.env` is in `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect the repository.
3. Under **Advanced settings → Secrets**, add each `.env` variable in TOML format:
   ```toml
   GOOGLE_API_KEY = "AIzaSy..."
   GEMINI_MODEL = "gemini-2.5-flash-lite-preview-09-2025"
   EMBEDDING_MODEL = "models/gemini-embedding-001"
   ```
4. Click **Deploy**.

> **Important:** ChromaDB's local file-based vector store (`./vectorstore/`) does **not** persist between Streamlit Cloud deployments. For persistent storage in production, replace ChromaDB with a cloud-hosted vector database such as Pinecone, Weaviate, or Qdrant.

### Docker (Optional)

Create a `Dockerfile`:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install google-genai
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

Build and run:

```bash
docker build -t enterprise-docbot .
docker run -p 8501:8501 --env-file .env enterprise-docbot
```

### Environment Security Checklist

- [ ] `.env` is listed in `.gitignore` — never commit API keys
- [ ] API keys are set as secrets in the deployment platform
- [ ] Old or unused API keys are revoked in [AI Studio](https://aistudio.google.com)
- [ ] Google Cloud billing is enabled on the project linked to the API key

---

## Limitations & Challenges

### Known Limitations

**1. Context Window Constraints**
Long documents are chunked into 1000-character segments. Questions that require synthesizing information across many non-adjacent chunks may result in incomplete answers, as only the top-k (default: 5) chunks are retrieved.

**2. Table and Structure Loss in PDFs**
PDFs with complex multi-column layouts, nested tables, or form fields are converted to flat text. Structural relationships between cells are lost, which can cause incorrect answers for tabular data queries.

**3. Image and Diagram Blindness**
Images, charts, and diagrams embedded in documents are not extracted. The system only operates on text content.

**4. Multi-hop Reasoning**
Questions requiring the system to chain facts across multiple separate documents or widely separated passages are not reliably answered. The top-k retrieval model does not explicitly reason across all document content.

**5. Hallucination Risk**
The ValidatorAgent reduces hallucinations but cannot eliminate them. The LLM may still generate plausible-sounding but incorrect statements, especially when retrieved context is sparse or ambiguous.

**6. No Real-time Data**
The system only answers from uploaded documents. It has no access to the internet or live data sources.

---

### Challenges Faced During Development

**1. Google API Model Deprecation**

*Problem:* The `gemini-2.0-flash` model used in the initial configuration was deprecated and returned a `404 NOT_FOUND` error for new API keys. `gemini-2.0-flash-lite` was also unavailable.

*Resolution:* Added a model discovery command using `client.models.list()` to dynamically identify available models. Updated `GEMINI_MODEL` in `.env` to use models confirmed as available for the current API key (`gemini-2.5-flash-lite-preview-09-2025`). The model name must match what the API reports — no assumptions can be made about version availability.

---

**2. SDK Package Mismatch**

*Problem:* The source code imports `from google import genai` and uses `genai.Client(...)` — the newer `google-genai` SDK. However, `requirements.txt` listed `google-generativeai==0.8.3` (the older SDK with a different API surface). This caused an `ImportError: cannot import name 'genai' from 'google'` at runtime.

*Resolution:* Installed `google-genai` separately via `pip install google-genai`. The two packages coexist but serve different APIs. The code was written for `google-genai`; `google-generativeai` is only retained as a transitive dependency of `langchain-google-genai`.

---

**3. Quota Exhaustion on First Run**

*Problem:* On the very first document upload, the application hit a `429 RESOURCE_EXHAUSTED` error for the Google Generative AI free tier. The error reported `limit: 0`, indicating the daily quota had been fully consumed — not that no free usage exists.

*Root cause:* The original `_embed_texts()` function in `vector_store.py` made **one separate API call per document chunk** in a for-loop. A medium-sized PDF can produce 50–100+ chunks, which instantly exceeds the free-tier limit of ~15 requests per minute and ~1,500 requests per day.

*Resolution:*
- Refactored `_embed_texts()` to pass all chunk texts in a **single batched API call**, reducing N embedding calls to 1 per document.
- Added exponential backoff retry (5 attempts: 15s → 30s → 60s → 120s → 240s) for `429` errors in both `_embed_texts()` and `query_rag()`.
- Guided the user to link a **Google Cloud billing account** to the project (separate from AI Studio billing) to increase quota limits.

---

**4. Free Tier vs. Paid Tier Quota Confusion**

*Problem:* Adding a payment method in Google AI Studio did not immediately increase quota limits. The `limit: 0` errors continued.

*Root cause:* Google AI Studio billing and Google Cloud Project billing are separate systems. API quota is governed by the **Google Cloud Project** associated with the API key, not by AI Studio account settings.

*Resolution:* Directed the user to Google Cloud Console → Billing to link a billing account directly to the Cloud project. Quotas are updated within ~15 minutes of billing activation.

---

**5. ChromaDB Duplicate Chunk Indexing**

*Problem:* Re-uploading the same file would duplicate all its chunks in the vector store, degrading retrieval quality and wasting storage.

*Resolution:* Chunk IDs are generated deterministically from the source filename and chunk index (`{source}::chunk::{i}`). ChromaDB's `upsert()` operation overwrites existing entries with the same ID, making re-indexing idempotent.

---

**6. CSV Parsing Variability**

*Problem:* LangChain's `CSVLoader` fails on malformed or non-standard CSV files (encoding issues, inconsistent delimiters).

*Resolution:* Implemented a two-stage fallback in `_load_csv()`: try `CSVLoader` first; if it raises an exception, fall back to `pandas.read_csv()` with the entire DataFrame converted to a string. This sacrifices row-level granularity but ensures the content is ingested.

---

*© 2025 Capstone Project — Generative AI and ML*
