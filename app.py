"""
Streamlit Web UI — Multi-Agent RAG Knowledge Assistant.

Run with:
    streamlit run app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
)

# ── Custom Styling ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
    }
    .main-header p {
        color: #a0a0b8;
        font-size: 1rem;
    }
    .source-chip {
        display: inline-block;
        background: rgba(102, 126, 234, 0.15);
        color: #667eea;
        padding: 0.2rem 0.7rem;
        border-radius: 12px;
        margin: 0.2rem;
        font-size: 0.8rem;
        border: 1px solid rgba(102, 126, 234, 0.3);
    }
    div[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95);
    }
</style>
""", unsafe_allow_html=True)


# ── Initialise session state ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "graph" not in st.session_state:
    st.session_state.graph = None
if "sources_log" not in st.session_state:
    st.session_state.sources_log = []


# ── Load graph (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading knowledge base...")
def load_graph():
    """Build or load FAISS index and compile the multi-agent graph."""
    if not os.getenv("OPENAI_API_KEY"):
        st.error("⚠️ Set OPENAI_API_KEY in your .env file.")
        st.stop()

    from src.ingestion import ingest, load_vector_store
    from src.graph import build_graph

    index_path = Path("faiss_index")
    if index_path.exists():
        vectorstore = load_vector_store("faiss_index")
    else:
        vectorstore = ingest("docs", "faiss_index")

    return build_graph(vectorstore)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.sources_log = []
        st.rerun()

    if st.button("🔄 Re-ingest Documents", use_container_width=True):
        from src.ingestion import ingest
        with st.spinner("Re-ingesting..."):
            ingest("docs", "faiss_index")
        st.cache_resource.clear()
        st.success("✅ Documents re-ingested!")
        st.rerun()

    st.markdown("---")
    st.markdown("### 📚 Recent Sources")
    if st.session_state.sources_log:
        for src_list in reversed(st.session_state.sources_log[-5:]):
            for s in src_list:
                st.markdown(f'<span class="source-chip">{s}</span>', unsafe_allow_html=True)
    else:
        st.caption("Sources will appear here after your first query.")

    st.markdown("---")
    st.markdown(
        "<p style='color:#555; font-size:0.75rem; text-align:center;'>"
        "Multi-Agent RAG • LangGraph + FAISS + OpenAI"
        "</p>",
        unsafe_allow_html=True,
    )


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="main-header">'
    "<h1>🧠 Multi-Agent RAG Knowledge Assistant</h1>"
    "<p>Ask anything about Machine Learning & AI — powered by a multi-agent pipeline</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Load graph ───────────────────────────────────────────────────────────────
graph = load_graph()

# ── Display chat history ─────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────────────────────
if user_input := st.chat_input("Ask a question about ML & AI..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run multi-agent pipeline
    with st.chat_message("assistant"):
        with st.spinner("🔍 Retrieving → 🔀 Reranking → 🧠 Reasoning → ✍️ Formatting..."):
            result = graph.invoke({
                "query": user_input,
                "retrieved_docs": [],
                "retrieved_scores": [],
                "reasoning_output": "",
                "final_answer": "",
                "next_agent": "",
                "metadata": {},
                "chat_history": st.session_state.chat_history,
            })

        answer = result.get("final_answer", "I couldn't generate an answer.")
        sources = result.get("metadata", {}).get("sources", [])

        st.markdown(answer)

        if sources:
            chips = " ".join(
                f'<span class="source-chip">📄 {s}</span>' for s in sources
            )
            st.markdown(chips, unsafe_allow_html=True)

    # Update state
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.chat_history.append({
        "query": user_input,
        "answer": answer,
    })
    st.session_state.sources_log.append(sources)
