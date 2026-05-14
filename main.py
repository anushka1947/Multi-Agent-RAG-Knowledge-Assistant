"""
CLI Entry Point — Multi-Agent RAG Knowledge Assistant.

Run with:
    python main.py              # interactive Q&A loop
    python main.py --ingest     # force re-ingestion of documents
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


def _ensure_api_key():
    if not os.getenv("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY not set.\n"
            "  1. Copy .env.example to .env\n"
            "  2. Add your OpenAI API key\n"
        )
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent RAG Knowledge Assistant"
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Force re-ingestion of documents into FAISS",
    )
    parser.add_argument(
        "--docs-dir",
        default="docs",
        help="Path to the documents directory (default: docs/)",
    )
    parser.add_argument(
        "--index-dir",
        default="faiss_index",
        help="Path to the FAISS index directory (default: faiss_index/)",
    )
    args = parser.parse_args()

    _ensure_api_key()

    from src.ingestion import ingest, load_vector_store
    from src.graph import build_graph

    # --- Build or load FAISS index -------------------------------------------
    index_path = Path(args.index_dir)

    if args.ingest or not index_path.exists():
        print("\n📥 Ingesting documents...\n")
        vectorstore = ingest(args.docs_dir, args.index_dir)
    else:
        vectorstore = load_vector_store(args.index_dir)

    # --- Compile the multi-agent graph ---------------------------------------
    graph = build_graph(vectorstore)

    # --- Interactive Q&A loop ------------------------------------------------
    print("\n" + "=" * 60)
    print("  Multi-Agent RAG Knowledge Assistant")
    print("  Type your question and press Enter.")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60 + "\n")

    chat_history: list[dict] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Run the graph
        result = graph.invoke({
            "query": user_input,
            "retrieved_docs": [],
            "retrieved_scores": [],
            "reasoning_output": "",
            "final_answer": "",
            "next_agent": "",
            "metadata": {},
            "chat_history": chat_history,
        })

        answer = result.get("final_answer", "No answer generated.")
        sources = result.get("metadata", {}).get("sources", [])

        print(f"\n🤖 Assistant: {answer}\n")

        # Update conversation memory
        chat_history.append({
            "query": user_input,
            "answer": answer,
        })


if __name__ == "__main__":
    main()
