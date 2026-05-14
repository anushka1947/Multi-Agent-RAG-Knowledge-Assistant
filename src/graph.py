"""
LangGraph Orchestration — builds the multi-agent state graph.

The graph follows this flow:
    START → supervisor → retrieval → reranker → reasoning → response → END

The supervisor node acts as the entry point and router.
The reranker node (stretch goal) scores and re-orders retrieved chunks
using the LLM before passing them to the reasoning agent.
"""

from __future__ import annotations

import os
from typing import Any

from langgraph.graph import StateGraph, END, START
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.state import AgentState
from src.agents.retrieval_agent import make_retrieval_node
from src.agents.reasoning_agent import reasoning_node
from src.agents.response_agent import response_node


# ---------------------------------------------------------------------------
# Supervisor Node
# ---------------------------------------------------------------------------

def supervisor_node(state: AgentState) -> AgentState:
    """Entry-point node that initialises the state and routes to retrieval.

    In a more advanced system, the supervisor could perform intent
    classification (e.g. greeting vs. factual question) and route to
    different branches. For now it always starts with retrieval.
    """
    print(f"\n{'='*60}")
    print(f"[Supervisor] Received query: {state['query']!r}")
    print(f"{'='*60}")

    return {
        **state,
        "retrieved_docs": state.get("retrieved_docs", []),
        "retrieved_scores": state.get("retrieved_scores", []),
        "reasoning_output": state.get("reasoning_output", ""),
        "final_answer": state.get("final_answer", ""),
        "next_agent": "retrieval",
        "metadata": state.get("metadata", {}),
        "chat_history": state.get("chat_history", []),
    }


# ---------------------------------------------------------------------------
# Reranker Node (Stretch Goal)
# ---------------------------------------------------------------------------

def _build_reranker_node():
    """Return a reranker node that scores chunks with the LLM."""

    _DEFAULT_MODEL = "gpt-3.5-turbo"

    def reranker_node(state: AgentState) -> AgentState:
        """Re-score and re-order retrieved chunks by LLM-judged relevance."""
        query = state["query"]
        docs = state.get("retrieved_docs", [])
        scores = state.get("retrieved_scores", [])

        if len(docs) <= 1:
            print("[Reranker] ≤1 chunk — skipping rerank")
            return state

        print(f"[Reranker] Reranking {len(docs)} chunks")

        model = os.getenv("OPENAI_MODEL", _DEFAULT_MODEL)
        llm = ChatOpenAI(model=model, temperature=0)

        scored: list[tuple[float, str]] = []

        for i, doc_text in enumerate(docs):
            prompt = (
                f"Rate the relevance of the following passage to the question "
                f"on a scale of 0 to 10.\n\n"
                f"Question: {query}\n\n"
                f"Passage: {doc_text[:500]}\n\n"
                f"Reply with ONLY a single integer between 0 and 10."
            )
            try:
                resp = llm.invoke([HumanMessage(content=prompt)])
                raw = resp.content.strip()
                # Extract the first integer from the response
                relevance = int("".join(c for c in raw if c.isdigit())[:2])
                relevance = min(relevance, 10)
            except (ValueError, IndexError):
                relevance = 5  # default if parsing fails

            scored.append((relevance, doc_text))

        # Sort descending by relevance and keep top 4
        scored.sort(key=lambda x: x[0], reverse=True)
        top_docs = [text for _, text in scored[:4]]
        top_scores = [rel for rel, _ in scored[:4]]

        print(f"[Reranker] Top relevance scores: {top_scores}")

        return {
            **state,
            "retrieved_docs": top_docs,
            "retrieved_scores": [s / 10.0 for s in top_scores],
            "metadata": {
                **state.get("metadata", {}),
                "reranked": True,
                "rerank_scores": top_scores,
            },
        }

    return reranker_node


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_graph(vectorstore) -> Any:
    """Construct and compile the LangGraph state graph.

    Args:
        vectorstore: A loaded FAISS vector store instance.

    Returns:
        A compiled ``StateGraph`` runnable.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("retrieval", make_retrieval_node(vectorstore))
    graph.add_node("reranker", _build_reranker_node())
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("response", response_node)

    # Define edges
    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "retrieval")
    graph.add_edge("retrieval", "reranker")
    graph.add_edge("reranker", "reasoning")
    graph.add_edge("reasoning", "response")
    graph.add_edge("response", END)

    compiled = graph.compile()
    print("[Graph] Multi-agent pipeline compiled successfully")
    return compiled
