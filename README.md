# LOOPGUARD AI

**An ML-powered, multi-language code risk analyzer and RAG-assisted debugging platform.**

LoopGuard AI analyzes Python, Java, and C++ code to identify potentially risky patterns, estimate code risk, and provide context-aware debugging guidance. It combines syntax-aware parsing, static analysis, machine-learning-based risk assessment, and retrieval-augmented generation (RAG) in one developer-focused workflow.

> **Project focus:** Explainable code-risk detection, evidence-grounded debugging, and cross-language analysis.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-supported-ED8B00?logo=openjdk&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-supported-00599C?logo=cplusplus&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/UI-React-61DAFB?logo=react&logoColor=black)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## Why LOOPGUARD AI?

Traditional linters and static analyzers are useful, but individual warnings can lack context and may include false positives. LoopGuard AI aims to bring multiple analysis techniques together so developers can inspect findings, understand why a pattern may be risky, and explore practical remediation guidance.

## Project preview

The screenshots below show the current LoopGuard AI interface, including the multi-language code analyzer and its analysis workspace.

| Code analysis overview | Code editor and analysis options |
|---|---|
| ![LoopGuard AI code analysis overview](screenshots/code-analysis-overview.webp) | ![LoopGuard AI code editor](screenshots/code-analysis-editor.webp) |

> Screenshot files should be kept in the `screenshots/` directory. Add the two image files with the filenames shown above for the previews to render on GitHub.

## Core capabilities

- **Multi-language analysis:** Python, Java, and C++ support through Tree-sitter parsers.
- **Syntax-aware inspection:** AST and control-flow-oriented analysis using a shared intermediate representation.
- **Static code checks:** Rules covering arithmetic, control flow, loops, memory-related patterns, and security-oriented concerns.
- **ML-based risk assessment:** Feature-based models estimate risk and provide model-attribution information.
- **Explainable findings:** Risk score, severity, and confidence are treated as distinct signals.
- **RAG-assisted debugging:** Hybrid retrieval combines ChromaDB vector search and BM25, with reciprocal-rank fusion and reranking.
- **Debugging assistant:** Responses can use retrieved project knowledge and configured LLM providers.
- **Sandbox execution:** Optional isolated subprocess execution with timeouts and resource limits.
- **Developer interface:** React and Tailwind CSS frontend backed by a FastAPI service.

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | React, Vite, Tailwind CSS |
| Backend/API | Python, FastAPI, Pydantic |
| Parsing | Tree-sitter (Python, Java, C++) |
| Static analysis | AST, control-flow analysis, custom rules, Semgrep integration |
| Machine learning | scikit-learn, XGBoost, PyTorch; CodeBERT experiments |
| Retrieval / RAG | ChromaDB, BM25, reciprocal-rank fusion, cross-encoder reranking |
| LLM integrations | Gemini, OpenAI, Ollama, local providers |
| Data / persistence | SQLAlchemy, SQLite; PostgreSQL support |
| Testing | pytest |

## How it works

1. **Ingest** source files or a supported project archive.
2. **Detect and parse** the language using Tree-sitter.
3. **Build a shared representation** for downstream analysis.
4. **Run static checks** to identify suspicious or potentially unsafe patterns.
5. **Extract features and estimate risk** with the configured ML models.
6. **Retrieve relevant knowledge** from the indexed knowledge base.
7. **Generate debugging guidance** grounded in findings and retrieved references.
8. **Review the report** through the web interface or API.

## Architecture

```text
LOOPGUARD-AI/
├── frontend/                   # React + Tailwind CSS + Vite UI
├── backend/
│   ├── api/                    # FastAPI endpoints and schemas
│   ├── ingestion/              # File ingestion and language detection
│   ├── parser/                 # Tree-sitter parsers and UnifiedIR
│   ├── static_analysis/        # Static rules and analysis integrations
│   ├── feature_extraction/     # Cross-language feature extraction
│   ├── ml_engine/              # Model inference and feature attribution
│   ├── rag_engine/             # Hybrid retrieval and reranking
│   ├── llm_engine/             # Debugging assistant integrations
│   ├── risk_scoring/           # Risk scoring and confidence handling
│   ├── sandbox/                # Isolated code execution
│   ├── reporting/              # Analysis pipeline orchestration
│   └── database/               # SQLAlchemy models and persistence
├── ml/
│   ├── training/               # Model training and experiments
│   ├── evaluation/             # Evaluation scripts and reports
│   ├── experiments/            # Research benchmark suite
│   └── saved_models/           # Model artifacts and metrics
├── datasets/                   # Dataset preparation and documentation
├── knowledge_base/             # Security and language reference material
├── tests/                      # Unit, integration, and benchmark tests
└── research/                   # Literature review and methodology
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- Node.js and npm
- Git

Some model-training and local LLM workflows may require additional storage and compute resources.

### 1. Clone the repository

```bash
git clone https://github.com/jainam2408/LOOPGUARD-AI.git
cd LOOPGUARD-AI
```

### 2. Set up the Python environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example environment file if it exists:

```bash
cp .env.example .env
```

Configure only the providers you intend to use. The README's current configuration supports optional settings such as `DATABASE_URL`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, and `OLLAMA_BASE_URL`. Keep secrets in your local `.env` file; never commit API keys.

### 4. Start the backend

```bash
uvicorn backend.api.main:app --reload --port 8000
```

The API is expected at http://127.0.0.1:8000.

### 5. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite typically serves the development UI at http://localhost:5173.

### 6. Run tests

From the repository root:

```bash
pytest -v
```

### Optional: data, knowledge-base, and model workflows

Run these only when the corresponding modules and required data are available in your checkout:

```bash
python -m datasets.preprocessing.build_datasets
python -m knowledge_base.ingestion.ingest_kb
python -m ml.training.train_models
python -m ml.training.train_codebert
python -m ml.experiments.run_research_experiments
```

## Research and evaluation

The project includes a research-oriented structure for documenting methodology, training, and experiments. Model quality should be evaluated on held-out projects and reported with suitable metrics; a risk score should be interpreted as an estimate, not a guarantee that code is safe or vulnerable.

## Current development priorities

Known improvements are tracked in GitHub Issues. Current priorities include reducing false positives for guarded division, generating fixes from the actual source expressions, making explanations language-aware, calibrating heuristic severity, and adding regression tests.

- [View open issues](https://github.com/jainam2408/LOOPGUARD-AI/issues)

## Security and responsible use

- Treat analyzer findings as developer guidance, not proof of exploitability.
- Review suggested changes before applying them.
- Run untrusted code only in a properly isolated environment.
- Do not upload proprietary source code or secrets unless you are authorized to do so.
- Keep API keys and other credentials out of source control.

## Contributing

Contributions, bug reports, and improvement suggestions are welcome.

1. Open an issue describing the bug or proposed improvement.
2. Create a focused branch for your change.
3. Add or update tests for the behavior.
4. Run the relevant test suite.
5. Submit a pull request with a clear summary and test results.

## License

This project is distributed under the [MIT License](LICENSE).
