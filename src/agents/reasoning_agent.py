"""
Reasoning Agent — synthesises retrieved context and user query into a
step-by-step factual answer.

This agent constructs a prompt containing the retrieved document chunks
and the original question, then calls the LLM to produce intermediate
reasoning. It also incorporates chat history for multi-turn dialogue.
"""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.state import AgentState

# Default model — can be overridden via OPENAI_MODEL env var
_DEFAULT_MODEL = "gpt-3.5-turbo"

_SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Given the following context "
    "passages and a question, reason step by step and produce a concise "
    "factual answer. Do not make up information not present in the context. "
    "If the context does not contain enough information to answer, say so."
)


def reasoning_node(state: AgentState) -> AgentState:
    """LangGraph node that performs LLM-based reasoning over retrieved docs."""
    query = state["query"]
    retrieved_docs = state.get("retrieved_docs", [])
    chat_history = state.get("chat_history", [])

    print(f"[Reasoning Agent] Reasoning over {len(retrieved_docs)} chunk(s)")

    # -- Build context block --------------------------------------------------
    if retrieved_docs:
        context_block = "\n\n---\n\n".join(retrieved_docs)
    else:
        context_block = "(No relevant context was retrieved.)"

    # -- Build conversation history block -------------------------------------
    history_block = ""
    if chat_history:
        turns = []
        for turn in chat_history[-5:]:  # keep last 5 turns max
            turns.append(f"User: {turn.get('query', '')}")
            turns.append(f"Assistant: {turn.get('answer', '')}")
        history_block = (
            "\n\nPrevious conversation:\n" + "\n".join(turns) + "\n"
        )

    # -- Construct user message -----------------------------------------------
    user_content = (
        f"Context:\n{context_block}"
        f"{history_block}"
        f"\n\nQuestion: {query}"
    )

    # -- Call LLM -------------------------------------------------------------
    model = os.getenv("OPENAI_MODEL", _DEFAULT_MODEL)
    llm = ChatOpenAI(model=model, temperature=0)

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    reasoning_output = response.content

    print(f"[Reasoning Agent] Generated reasoning ({len(reasoning_output)} chars)")

    return {
        **state,
        "reasoning_output": reasoning_output,
    }
