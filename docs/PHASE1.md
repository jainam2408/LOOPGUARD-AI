# Phase 1 — Ingestion, Tree-sitter, and Unified IR

Phase 1 is the working parser. It does **not** run static rules, ML, RAG, or sandbox execution.

## What works

- Paste code or upload `.py` / `.java` / `.cpp` / `.h` / `.zip`
- Auto language detection (extension → lexical heuristics → Tree-sitter error rate)
- Tree-sitter AST for Python, Java, and C++
- Lowering into `UnifiedIR` (functions, loops, conditions, variables, calls)
- Syntax-error and missing-node reporting
- FastAPI `/api/parse` and `/api/parse/files`
- React Code Analysis page: **Parse AST** and **Analyze Code**

## Start the stack

```bash
# Backend
.venv/bin/uvicorn backend.api.main:app --reload --port 8000

# Frontend
cd frontend && npm run dev
```

Open http://localhost:5173 → **Code Analysis**.

## Parse a Python file (API)

```bash
curl -s -X POST http://127.0.0.1:8000/api/parse \
  -H 'Content-Type: application/json' \
  -d "{\"filename\":\"conditional_loop.py\",\"source_code\":$(python3 -c 'import json,pathlib; print(json.dumps(pathlib.Path("samples/python/conditional_loop.py").read_text()))')}"
```

Or CLI:

```bash
.venv/bin/python -m backend.parser samples/python/conditional_loop.py
.venv/bin/python -m backend.parser samples/java/MatrixScore.java
.venv/bin/python -m backend.parser samples/cpp/buffer_worker.cpp
.venv/bin/python -m backend.parser samples/python/syntax_error.py
```

## Tests

```bash
.venv/bin/pytest tests/unit/test_parser_and_static.py tests/unit/test_phase1_parse.py -v
```
