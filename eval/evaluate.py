"""
Evaluation Script — Multi-Agent RAG Knowledge Assistant.

Runs 10 benchmark questions through the multi-agent pipeline, uses an
LLM-as-judge to score each answer, and saves results to eval/results.json.

Run with:
    python eval/evaluate.py
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from src.ingestion import ingest, load_vector_store
from src.graph import build_graph


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

QA_FILE = Path(__file__).parent / "qa_pairs.json"
RESULTS_FILE = Path(__file__).parent / "results.json"
_DEFAULT_MODEL = "gpt-3.5-turbo"


# ---------------------------------------------------------------------------
# LLM-as-Judge
# ---------------------------------------------------------------------------

def judge_answer(question: str, ground_truth: str, predicted: str) -> int:
    """Ask GPT to score the predicted answer: 1 = relevant & correct, 0 = not.

    Returns:
        1 if the answer is judged relevant and correct, 0 otherwise.
    """
    model = os.getenv("OPENAI_MODEL", _DEFAULT_MODEL)
    llm = ChatOpenAI(model=model, temperature=0)

    prompt = (
        "You are an evaluation judge. Given a question, a ground-truth answer, "
        "and a predicted answer, determine if the predicted answer is relevant "
        "and factually correct with respect to the ground truth.\n\n"
        "Reply with ONLY '1' if the predicted answer is relevant and mostly "
        "correct, or '0' if it is irrelevant, incorrect, or missing key information.\n\n"
        f"Question: {question}\n\n"
        f"Ground Truth: {ground_truth}\n\n"
        f"Predicted Answer: {predicted}\n\n"
        "Score (0 or 1):"
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    try:
        score = int(raw[0])
        return 1 if score >= 1 else 0
    except (ValueError, IndexError):
        return 0


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation():
    """Execute the full benchmark and save results."""
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set.")
        sys.exit(1)

    # Load QA pairs
    with open(QA_FILE, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)

    print(f"📋 Loaded {len(qa_pairs)} QA pairs from {QA_FILE.name}\n")

    # Load or build vector store
    index_path = Path("faiss_index")
    if index_path.exists():
        vectorstore = load_vector_store("faiss_index")
    else:
        vectorstore = ingest("docs", "faiss_index")

    # Compile graph
    graph = build_graph(vectorstore)

    # Run evaluation
    results = []
    total_score = 0

    for i, qa in enumerate(qa_pairs, 1):
        question = qa["question"]
        ground_truth = qa["ground_truth"]

        print(f"[{i}/{len(qa_pairs)}] Q: {question}")

        # Invoke the pipeline
        result = graph.invoke({
            "query": question,
            "retrieved_docs": [],
            "retrieved_scores": [],
            "reasoning_output": "",
            "final_answer": "",
            "next_agent": "",
            "metadata": {},
            "chat_history": [],
        })

        predicted = result.get("final_answer", "")
        sources = result.get("metadata", {}).get("sources", [])

        # Judge the answer
        score = judge_answer(question, ground_truth, predicted)
        total_score += score

        entry = {
            "id": qa["id"],
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": predicted,
            "sources": sources,
            "score": score,
        }
        results.append(entry)

        status = "✅" if score == 1 else "❌"
        print(f"  {status} Score: {score}\n")

    # Compute overall score
    overall_score = total_score / len(qa_pairs) if qa_pairs else 0.0

    print("=" * 60)
    print(f"  OVERALL ANSWER-RELEVANCE SCORE: {overall_score:.2f}")
    print(f"  ({total_score}/{len(qa_pairs)} correct)")
    print("=" * 60)

    # Save results
    output = {
        "timestamp": datetime.now().isoformat(),
        "total_questions": len(qa_pairs),
        "correct_answers": total_score,
        "overall_score": round(overall_score, 2),
        "results": results,
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Results saved to {RESULTS_FILE}")
    return overall_score


if __name__ == "__main__":
    run_evaluation()
