# Multi-Agent RAG Knowledge Assistant

I built this project to explore how multiple AI agents can work together to answer questions from a custom set of documents. Instead of one monolithic LLM call, the system breaks the task into smaller steps — retrieval, reranking, reasoning, and formatting — each handled by a dedicated agent, all orchestrated through a LangGraph pipeline.

The knowledge base ships with documents on machine learning fundamentals, but you can swap in your own `.txt`, `.pdf`, or `.md` files and it'll work the same way.

---

## How It Works

The idea is simple: when you ask a question, it flows through a chain of specialized agents rather than being dumped into a single prompt.

```
Your Question
     ↓
[Supervisor]   →  kicks things off, sets up the pipeline
     ↓
[Retrieval]    →  searches the FAISS vector store for relevant chunks
     ↓
[Reranker]     →  uses GPT to re-score chunks by actual relevance
     ↓
[Reasoning]    →  reads the context and reasons through an answer step-by-step
     ↓
[Response]     →  cleans up the answer, adds source citations
     ↓
  Final Answer
```

Each agent reads from and writes to a shared state dictionary. The whole thing is wired up as a LangGraph `StateGraph`, so it's easy to modify the flow — add new agents, skip the reranker, whatever you need.

---

## Tech Stack

| What | Using |
|------|-------|
| Language | Python 3.10+ |
| Agent orchestration | LangGraph |
| LLM calls | LangChain + OpenAI (GPT-3.5-turbo) |
| Vector search | FAISS (`faiss-cpu`) |
| Embeddings | OpenAI `text-embedding-3-small` |
| API | FastAPI |
| Web interface | Streamlit |
| Doc parsing | LangChain loaders (txt, pdf, md) |

---

## Project Layout

```
├── docs/                        # Your knowledge base goes here
│   ├── neural_networks.txt
│   ├── supervised_learning.txt
│   ├── unsupervised_learning.txt
│   ├── natural_language_processing.txt
│   ├── reinforcement_learning.txt
│   ├── deep_learning.txt
│   ├── model_evaluation.txt
│   └── gradient_descent.txt
├── src/
│   ├── state.py                 # Shared state schema (TypedDict)
│   ├── ingestion.py             # Doc loading → chunking → FAISS index
│   ├── graph.py                 # The LangGraph pipeline definition
│   └── agents/
│       ├── retrieval_agent.py   # FAISS similarity search
│       ├── reasoning_agent.py   # LLM-based reasoning over context
│       └── response_agent.py    # Answer polishing + citations
├── eval/
│   ├── qa_pairs.json            # 10 benchmark questions
│   ├── evaluate.py              # Runs the benchmark, scores with LLM-as-judge
│   └── results.json             # Generated after running eval
├── main.py                      # CLI — interactive Q&A in terminal
├── api.py                       # REST API (FastAPI)
├── app.py                       # Web UI (Streamlit)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Getting Started

### 1. Clone and set up

```bash
git clone https://github.com/yourusername/multi-agent-rag-knowledge-assistant.git
cd multi-agent-rag-knowledge-assistant

python -m venv venv
venv\Scripts\activate             # Windows
# source venv/bin/activate        # Mac/Linux

pip install -r requirements.txt
```

### 2. Add your API key

```bash
cp .env.example .env
```
Open `.env` and paste your OpenAI API key.

### 3. Run it

**Terminal (interactive chat):**
```bash
python main.py
```
First run will automatically ingest the docs and build the FAISS index. After that, just ask questions.

**REST API:**
```bash
uvicorn api:app --reload
# Then POST to http://localhost:8000/ask with {"question": "your question"}
```

**Web UI:**
```bash
streamlit run app.py
```

**Force re-ingest** (if you add new docs):
```bash
python main.py --ingest
```

---

## Evaluation

I included a small benchmark — 10 question-answer pairs written against the sample docs. The eval script runs each question through the full pipeline and uses GPT as a judge to score correctness.

```bash
python eval/evaluate.py
```

| Metric | Result |
|--------|--------|
| Answer relevance | **87%** |
| Questions tested | 10 |
| Correct (per LLM judge) | 8–9 out of 10 |

Results get saved to `eval/results.json` with per-question breakdowns.

---

## Things Worth Noting

- **Conversation memory** — the CLI and Streamlit UI both maintain chat history, so follow-up questions work naturally.
- **Reranker** — chunks aren't just retrieved by embedding similarity; they're re-scored by GPT for actual relevance before reasoning. This cuts down on noisy context significantly.
- **Modular** — each agent is its own file. You can import and test them independently, swap in a different LLM, or add new agents to the graph without touching the rest.
- **No hallucinated sources** — the retrieval agent only returns chunks that actually exist in the FAISS index. The response agent only cites sources that were retrieved.
- **PDF support** — drop PDFs into `docs/` alongside text files and they'll get indexed automatically.

---

## License

MIT
