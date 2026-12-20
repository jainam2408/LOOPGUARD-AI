# LoopGuard AI — Dataset Sources, Licensing & Preprocessing Documentation

## 1. Reference Benchmark Datasets Investigated

| Dataset | Primary Focus | Languages | License / Terms | Usage in LoopGuard AI |
| :--- | :--- | :--- | :--- | :--- |
| **IBM Project CodeNet** | Algorithmic submissions, runtime/memory behavior, complexity classes | Python, Java, C++ | Apache-2.0 | Algorithmic complexity & runtime benchmark patterns (loops, recursion, O(n) vs O(n²) vs O(n³)). **Caveat:** CodeNet `Accepted` status does *not* imply bug-free or secure code, and `Time Limit Exceeded` / `Wrong Answer` does *not* imply a security vulnerability. |
| **NIST SARD / Juliet Test Suite** | Synthetic & real CWE-labeled good/bad test cases | Java, C/C++ | Public Domain (US Government work) | Structural templates for CWE-89 (SQLi), CWE-78 (OS Cmd Injection), CWE-120 (Buffer Overflow), CWE-369 (Divide by Zero), CWE-401 (Memory Leak), CWE-415 (Double Free), CWE-457 (Uninitialized Var), CWE-476/562, CWE-674 (Uncontrolled Recursion), CWE-835 (Infinite Loop). |
| **Devign** | Real-world open-source C/C++ vulnerability functions (FFmpeg, QEMU) | C / C++ | MIT / Academic Research | Memory management & pointer vulnerability patterns (buffer bounds, null/dangling pointers, allocation/deallocation mismatches). |
| **OWASP Benchmark** | Web security vulnerability test suite (TP/FP controls) | Java (adapted patterns for Python) | Apache-2.0 | False-positive control cases (parameterized queries, safe loaders, validated bounds) alongside true positives (CWE-78, CWE-89, CWE-94, CWE-502). |
| **MITRE CWE** | Canonical weakness taxonomy & remediation guidance | Language-agnostic | MITRE CWE Terms of Use (Free for research/commercial attribution) | Mapping detected rules and ML Model 2 classes to official CWE identifiers (`CWE-78`, `CWE-89`, `CWE-94`, `CWE-120`, `CWE-134`, `CWE-369`, `CWE-401`, `CWE-407`, `CWE-415`, `CWE-457`, `CWE-502`, `CWE-561`, `CWE-562`, `CWE-606`, `CWE-674`, `CWE-762`, `CWE-798`, `CWE-835`, `CWE-1121`). |

## 2. Anti-Leakage & Labeling Methodology

1. **Project/Repository Group Splitting (`GroupShuffleSplit`)**:
   - Every sample in `datasets/processed/` carries an explicit `project_id` representing its originating benchmark family / repository module.
   - Train, validation, and test splits are strictly partitioned by `project_id` so that variants from the same codebase or template family never appear in both training and evaluation sets.
2. **Hard Negative / False-Positive Controls**:
   - Safe samples explicitly include tricky constructs that naive regex tools misclassify (e.g., `while True:` with a reachable `break`, `new[]` paired cleanly with `delete[]`, `yaml.safe_load()`, parameterized SQL with `?` or `%s`, memoized recursion, and guarded `if divisor != 0:` division).
3. **No Naive Status-to-Label Conflation**:
   - Labels (`is_risky`, `cwe_category`) reflect verified defect/weakness presence rather than compilation or competitive-programming verdict status.
4. **Strict Featurization Ordering**:
   - All `StandardScaler` and encoding pipelines are fitted **strictly on the training split** and transformed on validation/test splits without peeking.
5. **Measured Runtime Telemetry (Model 3)**:
   - Runtime (`runtime_ms`) and memory (`peak_memory_kb`) targets are measured directly by compiling/executing real Python, Java, and C++ programs inside an isolated, resource-limited sandbox (`backend/sandbox/runner.py`) across explicit input sizes `N` (`input_size_n`). Static features alone cannot predict exact runtime for arbitrary programs with unknown inputs; therefore `input_size_n` and hardware/environment metadata are explicitly recorded alongside predictions.
