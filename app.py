"""
app.py — Task 2 & 10
Main Streamlit application — the user interaction layer.

Run with:
    streamlit run app.py
"""

import os
import logging
from pathlib import Path

import streamlit as st

# ── Bootstrap logging early ───────────────────────────────────────────────────
from src.utils import setup_logging, save_uploaded_file, get_file_icon, human_readable_size
setup_logging()
logger = logging.getLogger(__name__)

# ── Config validation ─────────────────────────────────────────────────────────
from src.config import validate_config, ALLOWED_EXTENSIONS
try:
    validate_config()
    CONFIG_OK = True
except EnvironmentError as e:
    CONFIG_OK = False
    CONFIG_ERROR = str(e)

# ── Core modules ──────────────────────────────────────────────────────────────
from src.document_ingestion import load_document
from src.text_processing    import chunk_documents
from src.vector_store       import add_documents, document_count, reset_vectorstore
from src.rag_pipeline       import query_rag
from src.agents             import AgentOrchestrator
from src.safety             import validate_query, sanitise_query, check_answer_quality, format_safe_error


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Enterprise DocBot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ═══════════════════════════════════════════════════════════════════════════════

if "chat_history"      not in st.session_state: st.session_state.chat_history      = []
if "indexed_files"     not in st.session_state: st.session_state.indexed_files     = []
if "orchestrator"      not in st.session_state: st.session_state.orchestrator      = None
if "agent_mode"        not in st.session_state: st.session_state.agent_mode        = False


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/8/8a/Google-Gemini-Logo.png", width=120)
    st.title("📚 DocBot")
    st.caption("Generative AI · RAG · Agentic AI")
    st.divider()

    # API key status
    if CONFIG_OK:
        st.success("✅ API Key configured")
    else:
        st.error(f"⚠️ {CONFIG_ERROR}")
        st.stop()

    # Indexed document count
    try:
        n = document_count()
        st.metric("Indexed Chunks", n)
    except Exception:
        st.metric("Indexed Chunks", "—")

    st.divider()

    # ── Mode Toggle ────────────────────────────────────────────────────────
    st.subheader("⚙️ Mode")
    agent_mode = st.toggle(
        "Agentic AI (Planner → Retriever → Validator)",
        value=st.session_state.agent_mode,
        help="When ON, uses a multi-agent pipeline. When OFF, uses direct RAG.",
    )
    st.session_state.agent_mode = agent_mode
    if agent_mode:
        st.info("🤖 Agents: Planner · Retriever · Validator")
    else:
        st.info("⚡ Direct RAG — faster, single-step")

    st.divider()

    # ── File Upload ────────────────────────────────────────────────────────
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, TXT, CSV, Excel, DOCX",
        type=[e.lstrip(".") for e in ALLOWED_EXTENSIONS],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if st.button("📥 Index Documents", use_container_width=True, type="primary"):
            progress = st.progress(0, text="Starting…")
            for i, uf in enumerate(uploaded_files):
                try:
                    progress.progress((i) / len(uploaded_files), text=f"Processing {uf.name}…")
                    path = save_uploaded_file(uf.read(), uf.name)
                    docs = load_document(path)
                    chunks = chunk_documents(docs)
                    added = add_documents(chunks)
                    if uf.name not in st.session_state.indexed_files:
                        st.session_state.indexed_files.append(uf.name)
                    st.success(f"✅ {uf.name} — {added} chunks")
                except Exception as exc:
                    st.error(f"❌ {uf.name}: {format_safe_error(exc)}")
            progress.progress(1.0, text="Done!")

    # Indexed file list
    if st.session_state.indexed_files:
        st.divider()
        st.subheader("📂 Indexed Files")
        for fname in st.session_state.indexed_files:
            ext = Path(fname).suffix
            st.write(f"{get_file_icon(ext)} {fname}")

    # Reset
    st.divider()
    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        reset_vectorstore()
        st.session_state.indexed_files = []
        st.session_state.chat_history  = []
        st.success("Knowledge base cleared.")
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PANEL
# ═══════════════════════════════════════════════════════════════════════════════

st.title("🤖 Enterprise Document Q&A")
st.caption(
    "Upload documents in the sidebar, then ask questions in natural language. "
    "The system retrieves relevant passages and generates grounded, cited answers."
)

# ── Chat History Display ──────────────────────────────────────────────────────
for entry in st.session_state.chat_history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] == "assistant" and "sources" in entry:
            with st.expander("📎 Sources"):
                for src in entry["sources"]:
                    page = f", page {src['page']}" if src.get("page") else ""
                    st.write(f"• {get_file_icon(Path(src['source']).suffix)} `{os.path.basename(src['source'])}`{page}")

        if entry["role"] == "assistant" and "plan" in entry:
            with st.expander("🧠 Agent Plan"):
                for i, q in enumerate(entry["plan"], 1):
                    st.write(f"{i}. {q}")

        if entry["role"] == "assistant" and "agent_steps" in entry:
            with st.expander("🔍 Agent Pipeline Steps"):
                for step in entry["agent_steps"]:
                    st.write(f"**{step['stage']}**: {step['output']}")


# ── Query Input ───────────────────────────────────────────────────────────────
query = st.chat_input("Ask a question about your documents…")

if query:
    # Sanitise & validate
    query = sanitise_query(query)
    valid, err_msg = validate_query(query)

    if not valid:
        st.error(f"⚠️ {err_msg}")
        st.stop()

    # Show user message
    st.session_state.chat_history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if st.session_state.agent_mode:
                    # ── Agentic pipeline ──────────────────────────────────
                    if st.session_state.orchestrator is None:
                        st.session_state.orchestrator = AgentOrchestrator()
                    result = st.session_state.orchestrator.run(query)
                    answer      = result["answer"]
                    sources     = []  # already cited inside answer
                    plan        = result.get("plan", [])
                    agent_steps = result.get("agent_steps", [])
                else:
                    # ── Direct RAG ────────────────────────────────────────
                    result = query_rag(query)
                    answer      = result["answer"]
                    sources     = result["sources"]
                    plan        = []
                    agent_steps = []

                # Quality check
                passed, warning = check_answer_quality(answer)
                if not passed:
                    answer = "⚠️ " + (warning or "The model could not generate a quality answer. Please try rephrasing.")

                st.markdown(answer)

                if warning and passed:
                    st.caption(f"ℹ️ {warning}")

                # Sources expander
                if sources:
                    with st.expander("📎 Sources"):
                        for src in sources:
                            page = f", page {src['page']}" if src.get("page") else ""
                            st.write(f"• {get_file_icon(Path(src['source']).suffix)} `{os.path.basename(src['source'])}`{page}")

                # Agent plan expander
                if plan:
                    with st.expander("🧠 Agent Plan"):
                        for i, q in enumerate(plan, 1):
                            st.write(f"{i}. {q}")

                if agent_steps:
                    with st.expander("🔍 Agent Pipeline Steps"):
                        for step in agent_steps:
                            st.write(f"**{step['stage']}**: {step['output']}")

                # Persist to history
                history_entry = {
                    "role"       : "assistant",
                    "content"    : answer,
                    "sources"    : sources,
                    "plan"       : plan,
                    "agent_steps": agent_steps,
                }
                st.session_state.chat_history.append(history_entry)

            except Exception as exc:
                err = format_safe_error(exc)
                st.error(f"❌ {err}")
                logger.exception("Unhandled error during query processing")
