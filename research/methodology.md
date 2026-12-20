# Research Methodology — LoopGuard AI

## 1. Unified Multi-Language Intermediate Representation
Python, Java, and C++ source files are parsed using **Tree-sitter** (`tree-sitter-python`, `tree-sitter-java`, `tree-sitter-cpp`) and lowered into a unified intermediate representation (`UnifiedIR`, defined in `backend/parser/ir.py`). The IR normalizes:
- Function/method boundaries, parameters, and call graphs (including direct recursion & base-case return detection).
- Loop constructs (`for`, `while`, `do_while`, comprehensions) with path-sensitive analysis tracking whether condition variables are updated on *all* reachable normal paths vs. *only conditionally*, plus reachable `break`/`return`/`throw` exits, step-direction mismatches, and floating-point equality checks.
- Variable declarations, initializations, external input taint sources, division operations, unreachable statements following unconditional terminators, and C++-specific memory operations (`new`/`new[]`/`delete`/`delete[]`/`malloc`/`free`, stack pointer returns, unbounded buffer copies).

From `UnifiedIR`, `extract_features()` extracts a fixed **37-dimensional numerical feature vector** (`36` language-agnostic structural/CFG/data-flow features + `language_id`) shared across all three languages.

## 2. Hybrid Static + ML Architecture & Calibration
1. **Static Analysis Engine (`backend/static_analysis/rules.py`)**: Executes deterministic AST/CFG rules and heuristic loop/data-flow checks, explicitly labeling every finding as either `confirmed_rule_violation` or `suspicious_pattern` with an epistemic note where halting or interprocedural uncertainty applies.
2. **Machine Learning Models (`ml/training/train_models.py`)**:
   - **Model 1 (Code Risk Classification)**: Calibrated Logistic Regression, Random Forest, and XGBoost (`CalibratedClassifierCV`, sigmoid Platt scaling) + PyTorch CodeBERT / Token-MLP sequence experiment (`ml/training/train_codebert.py`).
   - **Model 2 (CWE Vulnerability Detection)**: Multi-class Random Forest and XGBoost predicting CWE categories (`Safe`, `CWE-835`, `CWE-89`, `CWE-78`, `CWE-94/502`, `CWE-120`, `CWE-401/415/762`, `CWE-369`, `CWE-407/674`, `CWE-457/561`).
   - **Model 3 (Runtime & Memory Regression)**: Random Forest and XGBoost Regressors trained on **measured isolated sandbox execution telemetry** (`datasets/processed/runtime_complexity_dataset.csv`) conditioned on explicit input size `N` and `UnifiedIR` features.
3. **Anti-Leakage Protocol**:
   - Datasets are partitioned strictly by `project_id` / `program_id` using `GroupShuffleSplit(test_size=0.25, random_state=42)`.
   - All `StandardScaler` transformations are fitted strictly on training folds.
4. **Transparent Risk Scoring (`backend/risk_scoring/scorer.py`)**:
   - Combines saturating static rule severity ($S_{\text{static}} \in [0, 65]$) with Noisy-OR fusion of calibrated ML risk and vulnerability probabilities ($S_{\text{ML}} \in [0, 35]$).
   - Model Confidence ($[0, 1]$) is derived from calibrated probability margin and RF–XGBoost agreement, strictly separated from Severity Level.

## 3. Hybrid RAG & Grounded Debugging Pipeline
Authoritative sources (`knowledge_base/sources/knowledge_corpus.json`) are cleaned, chunked (520 chars, 90-char overlap), metadata-tagged (`doc_id`, `title`, `url`, `language`, `cwe_id`, `category`), embedded, and indexed in **ChromaDB** alongside a **BM25** lexical index (`rank_bm25`). Queries combine cosine similarity and BM25 scores via Reciprocal Rank Fusion (RRF) with language/CWE metadata boosting and optional Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`). If top scores fall below sufficiency thresholds, the assistant discloses insufficient evidence rather than fabricating explanations.

## 4. Security & Sandboxing
Untrusted code is never executed directly inside the application server process. Sandbox execution (`backend/sandbox/runner.py`) creates an isolated temporary directory, strips all environment variables (`env`), sets POSIX `RLIMIT_CPU`, `RLIMIT_FSIZE`, and `RLIMIT_NOFILE`, and kills the entire process group on wall-clock timeout.
