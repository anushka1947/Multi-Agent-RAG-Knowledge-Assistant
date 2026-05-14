"""
FastAPI REST Endpoint — Multi-Agent RAG Knowledge Assistant.

Run with:
    uvicorn api:app --reload
"""

import os
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """Incoming question payload."""
    question: str


class AnswerResponse(BaseModel):
    """Outgoing answer payload."""
    answer: str
    sources: list[str] = []
    metadata: dict = {}


# ---------------------------------------------------------------------------
# Application lifespan — load graph once at startup
# ---------------------------------------------------------------------------

_graph = None
_vectorstore = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load FAISS index and compile graph on startup."""
    global _graph, _vectorstore

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set in environment")

    from src.ingestion import ingest, load_vector_store
    from src.graph import build_graph

    index_path = Path("faiss_index")
    if index_path.exists():
        _vectorstore = load_vector_store("faiss_index")
    else:
        _vectorstore = ingest("docs", "faiss_index")

    _graph = build_graph(_vectorstore)
    print("✅ API ready")
    yield


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Agent RAG Knowledge Assistant",
    description="Ask questions over a custom document corpus using multi-agent RAG.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """Health-check endpoint."""
    return {"status": "ok", "index_loaded": _vectorstore is not None}


@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QueryRequest):
    """Run the multi-agent pipeline on the given question."""
    if _graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialised")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = _graph.invoke({
        "query": request.question,
        "retrieved_docs": [],
        "retrieved_scores": [],
        "reasoning_output": "",
        "final_answer": "",
        "next_agent": "",
        "metadata": {},
        "chat_history": [],
    })

    return AnswerResponse(
        answer=result.get("final_answer", ""),
        sources=result.get("metadata", {}).get("sources", []),
        metadata={
            k: v
            for k, v in result.get("metadata", {}).items()
            if k != "sources"
        },
    )
