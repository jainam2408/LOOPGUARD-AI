# Literature Review — Automated Code Risk Detection, Vulnerability Analysis, and Grounded Debugging

## 1. Static Analysis vs. Learned Program Representations
Classical static application security testing (SAST) and bug-finding engines rely on Abstract Syntax Trees (ASTs), Control-Flow Graphs (CFGs), and data-flow taint propagation rules (e.g., Semgrep, CodeQL, Clang Static Analyzer). While deterministic rules achieve high precision on syntactic anti-patterns (such as unbounded `gets()` or literal division by zero), they suffer from two well-known limitations:
1. **Halting Problem Undecidability (Rice's Theorem)**: Non-trivial semantic properties—such as arbitrary loop termination—are undecidable in general. Heuristic path-sensitive checks can flag suspicious patterns (e.g., conditional-only updates to loop control variables) without claiming mathematical proof of non-termination.
2. **Brittle Pattern Coverage**: Hard-coded signatures miss subtle structural risk combinations across large codebases and multi-language repositories.

## 2. Machine Learning & Pre-trained Code Transformers
To complement rule-based analyzers, researchers have trained both structural-feature classifiers (Random Forest, Gradient Boosted Trees / XGBoost on cyclomatic complexity, AST counts, and CFG indicators) and sequence transformers such as **CodeBERT** (Feng et al., 2020) on curated vulnerability datasets:
- **Devign** (Zhou et al., 2019): Graph neural networks and benchmark functions from QEMU/FFmpeg demonstrating that structural control/data-flow representations outperform raw token bags on C/C++ vulnerability detection.
- **NIST SARD / Juliet Test Suite**: Standardized CWE-indexed test cases providing paired "bad" and "good" (false-positive control) implementations across Java and C/C++.
- **OWASP Benchmark**: Evaluates true-positive vs. false-positive rates across web security CWEs (SQL Injection CWE-89, Command Injection CWE-78, Deserialization CWE-502).
- **IBM Project CodeNet** (Puri et al., 2021): Multi-language algorithmic corpus illustrating that competitive programming verdicts (`Accepted` vs `TLE`) do *not* equate directly to security correctness—requiring careful label curation.

## 3. Pitfalls in ML-for-Code Research
Recent empirical critiques (Arp et al., *Dos and Don'ts of Machine Learning in Computer Security*; Chakraborty et al., 2022) highlight severe methodological pitfalls:
- **Data Leakage via Random Splits**: Splitting functions randomly from the same repository allows models to memorize project identifiers or formatting styles rather than defect semantics. Project/repository-group splitting (`GroupShuffleSplit`) is essential.
- **Uncalibrated Probabilities & Conflating Severity with Confidence**: Raw tree ensemble scores are often poorly calibrated; post-hoc calibration (Platt scaling / isotonic regression) and separating defect *severity* from predictive *confidence* are critical for trustworthy developer tooling.

## 4. Retrieval-Augmented Generation (RAG) for Grounded Debugging
General-purpose LLMs frequently hallucinate non-existent vulnerabilities or mis-cite CWE identifiers when prompted on raw source code alone. Grounding LLM debugging explanations using hybrid retrieval (dense semantic embeddings + sparse BM25 lexical matching with Reciprocal Rank Fusion) over authoritative documentation (MITRE CWE, OWASP Cheat Sheets, official Python/Java/C++ manuals, and NIST SARD examples) constrains generation to verifiable evidence and enables explicit abstention when retrieval confidence is insufficient.
