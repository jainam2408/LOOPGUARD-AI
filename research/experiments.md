# Empirical Experiments & Results — LoopGuard AI

All experiments below were executed against the held-out project-grouped test split (`125` samples from `20` held-out project groups, zero project overlap with the `376` training samples across `58` project groups) and our RAG evaluation query suite. All metrics reflect actual measured outputs stored in `ml/saved_models/model_report.json`, `ml/saved_models/codebert_report.json`, and `ml/saved_models/experiments_results.json`.

---

## 1. Model 1 — Code Risk Classification (Held-Out Test Split, N = 125)

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | FPR | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Calibrated) | 0.9680 | 0.9512 | 1.0000 | 0.9750 | 1.0000 | 1.0000 | 0.0851 | 0.0247 |
| Random Forest (Calibrated) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0155 |
| XGBoost (Calibrated) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0129 |
| PyTorch Code-Token MLP (15 epochs) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | — |

**Top Unified IR Feature Importances (Random Forest):**
1. `ast_node_count` (0.2171)
2. `loc` (0.0880)
3. `num_conditionals` (0.0850)
4. `sloc` (0.0722)
5. `ast_max_depth` (0.0623)
6. `max_function_loc` (0.0436)
7. `cognitive_complexity` (0.0426)

---

## 2. Model 2 — Multi-Class CWE Vulnerability Detection (10 Classes)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Macro PR-AUC | FPR vs Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

*(Note: While tree ensembles separate the multi-project benchmark cleanly, real-world open-source code exhibits noisier boundaries; hence ML outputs are surfaced strictly as probabilistic risk signals alongside deterministic static checks.)*

---

## 3. Model 3 — Runtime & Peak Memory Regression (Measured Sandbox Telemetry)

Measured inside `backend/sandbox/runner.py` across **55** Python, Java, and C++ executions (40 train / 15 held-out `program_id` test executions):

| Target | Regressor | MAE | RMSE | R² |
| :--- | :--- | :---: | :---: | :---: |
| Runtime (`log1p(ms)` scale) | Random Forest Regressor | 0.379 | 0.534 | **0.8155** |
| Runtime (`log1p(ms)` scale) | XGBoost Regressor | 0.343 | 0.558 | **0.7985** |
| Runtime (`ms` scale) | Random Forest Regressor | 81.993 ms | 153.510 ms | 0.4678 |
| Runtime (`ms` scale) | XGBoost Regressor | 69.593 ms | 148.944 ms | **0.4990** |
| Peak Memory (`KB`) | Random Forest Regressor | 3334.68 KB | 5507.53 KB | 0.2078 |
| Peak Memory (`KB`) | XGBoost Regressor | 2425.42 KB | 4596.81 KB | **0.4481** |

**Caveat:** Static features + reference `N` explain asymptotic scaling trends across known benchmark structures, but cannot predict exact runtime for arbitrary programs with unknown input distributions.

---

## 4. Ablation Experiments (E1–E5) & Hypotheses (H1–H3)

| Experiment | Accuracy | Precision | Recall | F1-Score | FPR | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1: Static Analysis Only** | 0.7680 | 0.7290 | 1.0000 | 0.8432 | **0.6170** | 0.29 ms/file |
| **E2: ML Only** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 25.37 ms/file |
| **E3: Static + ML (Risk Fusion)** | 0.9680 | 0.9512 | 1.0000 | **0.9750** | **0.0851** | 25.66 ms/file |

- **H1 (Static + ML improves risk detection):** Confirmed on held-out projects — conservative heuristic rules in E1 achieve 100% recall but suffer a 61.7% false-positive rate on hard-negative controls (e.g., fixed small-bound nested loops, safely guarded functions). Combining static evidence with calibrated ML in E3 reduces FPR from **61.7% to 8.5%** and raises F1 from **0.8432 to 0.9750**.
- **H2 (Cross-Language Generalization via Unified IR without `language_id`):**
  - Train `{Java, C++}` -> Test `{Python}`: F1 = **0.8066**, PR-AUC = **0.9787**, ROC-AUC = 0.9530
  - Train `{Python, C++}` -> Test `{Java}`: F1 = **0.5455**, PR-AUC = **0.9075**, ROC-AUC = 0.8706
  - Train `{Python, Java}` -> Test `{C++}`: F1 = **0.8824**, PR-AUC = **0.9507**, ROC-AUC = 0.8980
  - Structural & loop/complexity patterns transfer strongly across languages in ranking quality (PR-AUC > 0.90 in all directions), though absolute decision thresholds shift for Java due to boilerplate class/method structure and C++-specific memory ops.
- **H3 (RAG Retrieval & Grounding — E4 & E5):**
  - **E4 (Hybrid `all-MiniLM-L6-v2` + BM25 + RRF)**: Across 10 debugging & CWE evaluation queries, **Recall@3 = 1.0000**, **MRR@3 = 0.9333**, mean retrieval latency = **12.06 ms**.
  - **E5 (Full Pipeline)**: **100% citation grounding rate** across 12 representative test files with **35.70 ms** mean end-to-end latency.
