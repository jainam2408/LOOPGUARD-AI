# LOOPGUARD AI
**An Intelligent ML-Powered Multi-Language Code Risk Detection and RAG-Based Debugging Assistant**

LoopGuard AI combines **Tree-sitter AST/CFG parsing**, a **custom static analysis engine**, **calibrated machine learning models** (Random Forest, XGBoost, Logistic Regression, and PyTorch/CodeBERT experiments), **ChromaDB + BM25 hybrid RAG retrieval**, **isolated sandbox execution**, and a **React + Tailwind CSS + FastAPI** web interface supporting **Python, Java, and C++**.

---

## Architecture Overview

```
LOOPGUARD-AI/
├── frontend/                   # React + Tailwind CSS + Vite developer UI
├── backend/
│   ├── api/                    # FastAPI REST endpoints & schemas
│   ├── ingestion/              # Multi-file / zip ingestion & auto language detection
│   ├── parser/                 # Tree-sitter Python/Java/C++ AST -> UnifiedIR
│   ├── static_analysis/        # AST/CFG/data-flow/loop/memory/security rules + Semgrep hook
│   ├── feature_extraction/     # 37-dim cross-language UnifiedIR feature extractor
│   ├── ml_engine/              # Calibrated inference (Models 1, 2, 3) & feature attributions
│   ├── rag_engine/             # Hybrid ChromaDB + BM25 + RRF + Cross-Encoder reranker
│   ├── llm_engine/             # Grounded debugging assistant (Gemini / OpenAI / Ollama / Local)
│   ├── risk_scoring/           # Transparent 0-100 risk score (Severity vs Confidence)
│   ├── sandbox/                # Isolated subprocess runner (scrubbed env, timeouts, RLIMITs)
│   ├── reporting/              # End-to-end analysis pipeline orchestrator
│   └── database/               # SQLAlchemy ORM (SQLite default, PostgreSQL supported)
├── ml/
│   ├── training/               # Leak-free GroupShuffleSplit training + CodeBERT experiment
│   ├── evaluation/             # Evaluation scripts & saved reports
│   ├── experiments/            # Empirical E1-E5 & H1-H3 benchmark suite
│   └── saved_models/           # Trained .joblib/.pt artifacts & metrics JSON
├── datasets/
│   ├── preprocessing/          # Multi-project dataset & measured sandbox runtime builder
│   └── README.md               # Dataset licenses, anti-leakage & labeling docs
├── knowledge_base/
│   ├── sources/                # Curated CWE, OWASP, NIST SARD & official language docs
│   └── ingestion/              # Text cleaning, chunking, embedding & ChromaDB indexing
├── tests/
│   ├── unit/
│   ├── integration/
│   └── benchmark/
└── research/
    ├── literature_review.md
    ├── methodology.md
    └── experiments.md
```

---

## Quickstart

### 1. Python Environment & Dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Build Knowledge Base, Datasets, Train Models & Run Experiments
```bash
# 1. Build multi-project code dataset + measured sandbox runtime dataset
.venv/bin/python -m datasets.preprocessing.build_datasets

# 2. Index RAG knowledge base into ChromaDB + BM25
.venv/bin/python -m knowledge_base.ingestion.ingest_kb

# 3. Train Models 1, 2, 3 + PyTorch/CodeBERT experiment + E1-E5 research benchmarks
.venv/bin/python -m ml.training.train_models
.venv/bin/python -m ml.training.train_codebert
.venv/bin/python -m ml.experiments.run_research_experiments
```

### 3. Run Tests
```bash
.venv/bin/pytest -v
```

### Phase 1 — Parse only (Tree-sitter Unified IR)
```bash
.venv/bin/python -m backend.parser samples/python/conditional_loop.py
.venv/bin/python -m backend.parser samples/java/MatrixScore.java
.venv/bin/python -m backend.parser samples/cpp/buffer_worker.cpp
.venv/bin/pytest tests/unit/test_phase1_parse.py -v
```
See `docs/PHASE1.md` for the parse API, UI **Parse AST** button, and Phase 1 checklist.

### 4. Start Backend & Frontend
```bash
# Terminal 1: FastAPI backend (http://127.0.0.1:8000)
.venv/bin/uvicorn backend.api.main:app --reload --port 8000

# Terminal 2: React + Tailwind frontend (http://localhost:5173)
cd frontend && npm install && npm run dev
```

### Configuration (`.env`)
Copy `.env.example` to `.env` to configure optional PostgreSQL (`DATABASE_URL`) or live LLM providers (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or local `OLLAMA_BASE_URL`). Without external API keys, LoopGuard AI runs 100% locally using its RAG-grounded deterministic synthesizer.
