"""
Retrieval Agent — performs semantic search over the FAISS vector store.

This agent queries the vector store with the user's question, filters by
a relevance score threshold, and populates the shared state with the
top matching document chunks and their source metadata.
"""

from __future__ import annotations

import os
from typing import Callable

from langchain_community.vectorstores import FAISS

from src.state import AgentState


# FAISS distance → cosine similarity conversion
# FAISS returns L2 distances for IndexFlatL2. For normalised embeddings the
# relationship is:  L2_distance = 2 * (1 - cosine_similarity)
# OpenAI embeddings are normalised, so we can convert.
_L2_TO_COSINE = lambda d: 1.0 - d / 2.0


def make_retrieval_node(
    vectorstore: FAISS,
    k: int = 6,
    score_threshold: float = 0.40,
) -> Callable[[AgentState], AgentState]:
    """Factory that returns a retrieval graph-node bound to *vectorstore*.

    Args:
        vectorstore: A FAISS vector store loaded via ``load_vector_store``.
        k: Number of candidate chunks to retrieve before filtering.
        score_threshold: Minimum cosine-similarity score to keep a chunk.
                         Lowered from 0.75 to 0.40 because OpenAI
                         ``text-embedding-3-small`` cosine scores are
                         generally in the 0.3–0.6 range for topical matches.

    Returns:
        A callable that conforms to the LangGraph node signature.
    """

    def retrieval_node(state: AgentState) -> AgentState:
        query = state["query"]
        print(f"[Retrieval Agent] Searching for: {query!r}")

        results_with_scores = vectorstore.similarity_search_with_score(query, k=k)

        filtered_docs: list[str] = []
        filtered_scores: list[float] = []
        sources: list[str] = []

        for doc, distance in results_with_scores:
            score = _L2_TO_COSINE(distance)
            if score >= score_threshold:
                filtered_docs.append(doc.page_content)
                filtered_scores.append(round(score, 4))
                source = os.path.basename(
                    doc.metadata.get("source", "unknown")
                )
                if source not in sources:
                    sources.append(source)

        print(
            f"[Retrieval Agent] Retrieved {len(filtered_docs)} chunk(s) "
            f"from {len(sources)} source(s)"
        )

        return {
            **state,
            "retrieved_docs": filtered_docs,
            "retrieved_scores": filtered_scores,
            "metadata": {
                **state.get("metadata", {}),
                "sources": sources,
                "retrieval_count": len(filtered_docs),
            },
        }

    return retrieval_node
