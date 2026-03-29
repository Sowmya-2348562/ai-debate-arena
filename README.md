# ⚔️ AI Debate Arena

> A multi-agent RAG system that goes beyond retrieval — it audits context quality, detects hallucinations in real time, and evaluates LLM outputs with measurable metrics.
> Built as a full pipeline: retrieval → auditing → adversarial debate → claim verification → judgment → synthesis.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green)
![LangGraph](https://img.shields.io/badge/LangGraph-latest-orange)
![Groq](https://img.shields.io/badge/LLM-Groq%20Free%20Tier-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)



## 🎯 What This Is

Most RAG projects just retrieve documents and answer questions.
This one does something harder — it runs a full multi-agent pipeline where:

- A **RAG Auditor** scores every retrieved chunk for relevance before any agent sees it
- A **Defender** argues for the topic using verified facts
- A **Devil's Advocate** challenges every claim using the same sources
- A **Fact Checker** verifies claims made during the debate and flags hallucinations
- A **Judge** scores both sides and declares a winner
- A **Synthesizer** produces a clean, structured final summary

Everything is orchestrated with **LangGraph** as a stateful graph.
Every run produces **real metrics** — retrieval quality, hallucination rate, credibility scores.



## 🏗️ Architecture
```
User Input (Topic)
       ↓
┌─────────────────────────────────┐
│  RAG LAYER                      │
│  Wikipedia → chunk → embed      │
│  Auditor scores each chunk      │
│  Re-ranks by relevance score    │
└─────────────────────────────────┘
       ↓
┌─────────────────────────────────┐
│  LANGGRAPH AGENT PIPELINE       │
│                                 │
│  1. RAG Auditor Node            │
│  2. Defender Node       ←─┐    │
│  3. Devil's Advocate Node ─┘    │  loops N rounds
│  4. Judge Node                  │
│  5. Synthesizer Node            │
└─────────────────────────────────┘
       ↓
┌─────────────────────────────────┐
│  METRICS LAYER                  │
│  Retrieval relevance score      │
│  Hallucination flag rate        │
│  Per-agent credibility          │
│  Pipeline timing                │
└─────────────────────────────────┘
       ↓
  Streamlit Dashboard
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 RAG Auditor | Scores chunks 0.0–1.0, filters weak ones, re-ranks by relevance |
| 🤖 Multi-agent debate | Defender vs Devil's Advocate across configurable rounds |
| 🔬 Fact checker | Extracts claims, verifies against sources, flags hallucinations |
| ⚖️ Judge agent | Scores both sides out of 10, declares a winner |
| 🔵 Synthesizer | Produces clean structured summary with key insights |
| 📊 Metrics dashboard | Live retrieval quality, hallucination rate, agent scores |
| 📜 Debate history | Last 20 debates saved locally with winner and duration |
| 💾 Export | Download full debate transcript as JSON |
| 🆓 100% free | Groq + HuggingFace + ChromaDB — no paid APIs |

---

## 🧠 Agent Design

### 1. RAG Auditor
Retrieves 6 chunks from ChromaDB, scores each for relevance using a
zero-temperature LLM call, filters below 0.7 threshold, re-ranks remainder.
Prevents garbage context from reaching debate agents.

### 2. Defender
Receives only audited, high-quality context.
Argues strongly in favour of the topic.
Output is immediately passed to the Fact Checker.

### 3. Devil's Advocate
Receives the same audited context plus debate history.
Challenges every argument made by the Defender.
Also fact-checked immediately after speaking.

### 4. Fact Checker
Extracts up to 3 factual claims per argument.
Verifies each claim against RAG context.
Returns verdict (SUPPORTED / UNSUPPORTED / PARTIAL) with confidence score.
Produces per-argument credibility score.

### 5. Judge
Reads the full debate transcript.
Scores both agents on facts, argument strength, and persuasiveness.
Declares a winner with one sentence reasoning.

### 6. Synthesizer
Reads everything — debate, verdict, fact-check summaries, retrieval metrics.
Produces a structured summary with key insights and a bottom line.

---

## 📁 Project Structure
```
ai-debate-arena/
├── .env                    # API keys (never commit this)
├── app.py                  # Streamlit UI
├── requirements.txt        # All dependencies
├── history.json            # Auto-generated debate history
├── rag/
│   ├── __init__.py
│   ├── retriever.py        # Wikipedia fetch + ChromaDB pipeline
│   └── auditor.py          # Chunk scoring + re-ranking
├── agents/
│   ├── __init__.py
│   ├── debate_agents.py    # Defender, Devil's Advocate, Judge
│   ├── fact_checker.py     # Claim extraction + verification
│   └── synthesizer.py      # Final summary agent
├── graph/
│   ├── __init__.py
│   └── debate_graph.py     # LangGraph orchestration
├── metrics/
│   ├── __init__.py
│   └── tracker.py          # Metrics collection
└── eval/
    ├── __init__.py
    └── full_eval.py        # 4-study evaluation suite
```

---

## • Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/ai-debate-arena.git
cd ai-debate-arena
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get free API keys

| Service | Link | What for |
|---|---|---|
| Groq | [console.groq.com](https://console.groq.com) | LLM — free, fast |
| HuggingFace | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) | Embeddings — free |

### 5. Create `.env` file
```
GROQ_API_KEY=your_groq_key_here
HF_TOKEN=your_hf_token_here
```

### 6. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 7. Run the evaluation suite
```bash
python eval/full_eval.py
```

---

## 📊 Evaluation Results

Ran a **4-study automated evaluation suite** across 5 diverse topics.

### Study 1 — RAG Context Quality
| Topic | Chunks Retrieved | Avg Relevance | Quality Rate |
|---|---|---|---|
| AI will replace humans | 8 | 0.10 | 0.0% |
| Social media is harmful | 8 | 0.86 | 100.0% |
| Remote work is better | 8 | 0.71 | 62.5% |
| Cryptocurrency is future | 8 | 0.81 | 100.0% |
| Climate change exaggerated | 8 | 0.80 | 100.0% |

**Average: 72.5% quality rate · 0.657 avg relevance score**

### Study 2 — Ablation Study
| Configuration | Chunks Used | Hallucinations Flagged |
|---|---|---|
| No auditor (raw retrieval) | 8 | 0 |
| Auditor only | 3 | 0 |
| Full system | 3 | 3 |

**Key finding:** Hallucinations originate from agents arguing beyond
retrieved context — not from poor retrieval quality. Even with perfect
retrieval, agents fill gaps with plausible but unverified claims when
source documents lack sufficient coverage of the topic.

### Study 3 — Speed Benchmark
| Component | Time |
|---|---|
| RAG retrieval | 8.55s |
| Auditor scoring | 19.43s |
| Fact checking | 6.21s |
| **Full pipeline** | **47.18s** |

Auditor is the primary latency bottleneck — LLM-based chunk scoring
adds overhead but ensures only high-quality context reaches agents.

### Study 4 — Claim Verification
- **45 total claims** verified across 5 topics
- **15.5% average hallucination flag rate**
- **62.5% of chunks filtered** at 0.7 relevance threshold
- Topics with thin Wikipedia coverage showed highest hallucination rates

### What These Numbers Mean
Most RAG projects retrieve and generate. This project **measures**:
- Is the retrieved context actually relevant?
- Are the generated claims grounded in sources?
- Which component is the performance bottleneck?
- Does removing a component actually change output quality?

That evaluation thinking is what separates production RAG from tutorials.

---

## 💡 Key Technical Decisions

**Why LangGraph over AgentExecutor?**
LangGraph gives explicit state management — every agent reads and writes
to a shared `DebateState` TypedDict. This makes the pipeline debuggable,
testable, and easy to extend. AgentExecutor hides state; LangGraph exposes it.

**Why LLM-as-judge for fact checking?**
Same methodology used by RAGAS, TruLens, and G-Eval. A zero-temperature
LLM verifying claims against source documents is a consistent, automated
signal — more scalable than human labeling for a demo system.

**Why score chunks before they reach agents?**
Garbage in, garbage out. Without the auditor, agents receive all retrieved
chunks regardless of relevance. Scoring and filtering ensures the LLM
context window contains only high-signal information.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq — Llama 3.3 70B, free tier |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 — local, free |
| Vector store | ChromaDB — local, no server needed |
| Agent framework | LangGraph + LangChain |
| UI | Streamlit |
| Data source | Wikipedia |
| Evaluation | Custom 4-study eval suite |

---

## 🔮 Roadmap

- [ ] Replace Wikipedia with real-time Tavily web search
- [ ] Add confidence gating to stop agents arguing beyond context
- [ ] Streaming output — arguments appear token by token
- [ ] Persistent Pinecone vector store across sessions
- [ ] Upload custom PDF as debate source document
- [ ] Deploy to Streamlit Cloud

---

## 🐛 Bugs Found & Fixed During Development

1. **Score comparison bug** — original auditor compared raw doc objects
   instead of relevance scores, meaning threshold filtering was never
   applied. Discovered via eval suite. Fixed by correcting comparison logic.

2. **Fallback bypass bug** — fallback for empty results returned
   unfiltered docs, bypassing the entire auditor. Fixed to only
   trigger when retrieval itself returns zero results.

Both bugs were discovered by writing the evaluation pipeline —
not by reading the code. This is why evaluation matters.

---

## 💬 What I Learned

- RAG quality depends more on what you filter out than what you retrieve
- Multi-agent systems need explicit state — LangGraph over AgentExecutor
- Hallucinations in debate systems come from argument generation, not retrieval
- Writing an eval suite finds bugs that code review misses
- Free-tier APIs are powerful enough for production-grade demos

---

## 📄 License

MIT — free to use, modify, and build on.

---

*Built with a focus on measurable RAG quality, hallucination detection, and system evaluation.* 🚀