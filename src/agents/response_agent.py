"""
Response Agent — polishes the reasoning output into a clean, cited answer.

Takes the intermediate reasoning from the Reasoning Agent, formats it
into a user-friendly response, and appends source citations when available.
"""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.state import AgentState

_DEFAULT_MODEL = "gpt-3.5-turbo"

_SYSTEM_PROMPT = (
    "You are a helpful formatting assistant. Polish the following reasoning "
    "into a clear, helpful, and concise response for the user. "
    "Preserve all factual details. "
    "If source citations are available, add them at the end under a "
    "'Sources' heading. Do not invent sources."
)


def response_node(state: AgentState) -> AgentState:
    """LangGraph node that formats the reasoning into a final answer."""
    reasoning = state.get("reasoning_output", "")
    sources = state.get("metadata", {}).get("sources", [])

    print("[Response Agent] Formatting final answer")

    # -- Build source info ----------------------------------------------------
    source_info = ""
    if sources:
        formatted = ", ".join(sources)
        source_info = f"\n\nAvailable sources: {formatted}"

    # -- Call LLM for polishing -----------------------------------------------
    user_content = (
        f"Reasoning to polish:\n{reasoning}"
        f"{source_info}"
    )

    model = os.getenv("OPENAI_MODEL", _DEFAULT_MODEL)
    llm = ChatOpenAI(model=model, temperature=0)

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    final_answer = response.content

    print(f"[Response Agent] Final answer ready ({len(final_answer)} chars)")

    return {
        **state,
        "final_answer": final_answer,
    }
