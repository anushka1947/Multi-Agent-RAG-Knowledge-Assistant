"""
State schema for the Multi-Agent RAG Knowledge Assistant.

Defines the shared state object that flows through the LangGraph pipeline.
Each agent reads from and writes to specific fields in this state.
"""

from typing import TypedDict, Optional


class AgentState(TypedDict):
    """Shared state passed between all agents in the LangGraph pipeline.

    Attributes:
        query: The original user question.
        retrieved_docs: Raw text chunks retrieved from the FAISS vector store.
        retrieved_scores: Relevance scores for each retrieved chunk.
        reasoning_output: Intermediate reasoning produced by the reasoning agent.
        final_answer: The polished final answer returned to the user.
        next_agent: Routing directive set by the supervisor (used for control flow).
        metadata: Auxiliary data including source filenames, timestamps, and scores.
        chat_history: List of previous (query, answer) pairs for multi-turn dialogue.
    """
    query: str
    retrieved_docs: list[str]
    retrieved_scores: list[float]
    reasoning_output: str
    final_answer: str
    next_agent: str
    metadata: dict
    chat_history: list[dict]
