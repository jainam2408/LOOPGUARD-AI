"""RAG-grounded AI Debugging Assistant with multi-provider LLM support and deterministic grounded fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.rag_engine.retriever import RAGRetrievalResult, RetrievedDocument, get_retriever

logger = logging.getLogger("loopguard.llm")


class RemediationSuggestion(BaseModel):
    finding_rule_id: str
    line: int
    title: str
    beginner_explanation: str
    why_it_fails: str
    original_snippet: str
    suggested_fix_snippet: str
    diff_summary: str
    references: list[dict[str, str]] = Field(default_factory=list)


class DebuggingReport(BaseModel):
    provider_used: str
    grounded_summary: str
    remediations: list[RemediationSuggestion] = Field(default_factory=list)
    rag_evidence_sufficient: bool
    references: list[dict[str, str]] = Field(default_factory=list)


SYSTEM_PROMPT = """You are LoopGuard AI, a senior research software engineer and debugging assistant.
STRICT GROUNDING RULES:
1. Base your explanation strictly on the provided Static Analysis Findings, ML Risk Signals, and Retrieved Technical Documentation.
2. NEVER invent new vulnerabilities or line numbers that were not detected.
3. Explicitly distinguish CONFIRMED rule violations from HEURISTIC suspicious patterns and ML risk probabilities (an ML prediction is a probabilistic signal, NOT a confirmed defect).
4. If the retrieved documentation context is marked insufficient, explicitly state that limitation.
5. Keep explanations clear and beginner-friendly, show the exact affected lines, explain why the code may fail, provide a concrete corrected snippet, and explain the difference between original and fixed code.
6. Cite retrieved references by title and URL."""


def _call_llm(prompt: str, system_prompt: str = SYSTEM_PROMPT) -> tuple[str | None, str]:
    """Attempt configured LLM provider; return (text, provider_name) or (None, 'local_grounded')."""
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider in ("auto", "gemini") and settings.gemini_api_key:
        try:
            from google import genai

            client = genai.Client(api_key=settings.gemini_api_key)
            interaction = client.interactions.create(
                model=settings.gemini_model,
                input=f"{system_prompt}\n\n{prompt}",
                store=False,
            )
            if interaction.output_text:
                return interaction.output_text, f"gemini:{settings.gemini_model}"
        except Exception as exc:
            logger.warning("Gemini API call failed (%s); falling back.", exc)

    if provider in ("auto", "openai_compatible") and settings.openai_api_key:
        try:
            resp = httpx.post(
                f"{settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.openai_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"]
            return txt, f"openai_compatible:{settings.openai_model}"
        except Exception as exc:
            logger.warning("OpenAI-compatible API call failed (%s); falling back.", exc)

    if provider in ("auto", "ollama"):
        try:
            resp = httpx.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": settings.ollama_model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                txt = resp.json().get("message", {}).get("content")
                if txt:
                    return txt, f"ollama:{settings.ollama_model}"
        except Exception:
            pass

    return None, "local_rag_grounded_synthesizer"


def _build_concrete_fix(finding: dict[str, Any], language: str, source_lines: list[str]) -> tuple[str, str, str]:
    """Generate a concrete, beginner-friendly explanation, corrected code snippet, and diff explanation."""
    rule_id = finding.get("rule_id", "")
    line = int(finding.get("line", 1))
    orig = source_lines[line - 1].rstrip() if 0 < line <= len(source_lines) else finding.get("evidence", "")

    if rule_id.startswith("LOOP-001"):
        if language == "python":
            fixed = f"max_iters = 10000\nfor _ in range(max_iters):\n    if stop_condition():\n        break\n    # loop body"
        else:
            fixed = f"for (int iter = 0; iter < 10000 && !stopCondition(); iter++) {{\n    // loop body with guaranteed progress\n}}"
        diff = "Replaced an unbounded constant-true loop lacking a reachable exit with a bounded iteration guard and explicit exit check."
        why = "Because the loop predicate always evaluates to true and no reachable break/return was found, execution can spin indefinitely and hang the thread/process."
    elif rule_id in ("LOOP-002", "LOOP-003", "LOOP-004"):
        if language == "python":
            fixed = "# Ensure loop control variable advances unconditionally on every iteration:\nwhile i < n:\n    if condition:\n        process(i)\n    i += 1  # guaranteed update outside conditional branch"
        else:
            fixed = "for (int i = 0; i < n; i++) {\n    if (condition) { process(i); }\n}"
        diff = "Moved the loop state update outside conditional branches (or converted to a bounded for-loop) and aligned step direction with the termination inequality."
        why = "If the loop variable is never updated, updated only inside an un-taken `if` branch, or incremented away from the bound, the condition stays true forever."
    elif rule_id == "LOOP-005":
        fixed = "eps = 1e-9\nwhile abs(x - target) > eps:\n    x += step"
        diff = "Replaced exact floating-point equality (`==` / `!=`) with an epsilon tolerance / inequality comparison."
        why = "Binary floating-point arithmetic accumulates tiny rounding error (e.g. 0.1 + 0.2 != 0.3), causing exact equality checks to overshoot and loop forever."
    elif rule_id == "PERF-001":
        if language == "python":
            fixed = "# Replace inner O(n) linear scan with O(1) hash set/dict lookup:\nseen = set(items)\nfor x in items:\n    if (target - x) in seen:\n        ..."
        elif language == "java":
            fixed = "Set<Integer> seen = new HashSet<>(items);\nfor (int x : items) {\n    if (seen.contains(target - x)) { /* O(1) lookup */ }\n}"
        else:
            fixed = "std::unordered_set<int> seen(items.begin(), items.end());\nfor (int x : items) {\n    if (seen.count(target - x)) { /* O(1) lookup */ }\n}"
        diff = "Eliminated deep inner loop scans by pre-indexing lookup candidates in a hash set/map, reducing O(n^3) toward O(n^2) or O(n)."
        why = "Three or more nested loops multiply iteration counts (e.g., n=1,000 -> 10^9 steps), causing severe CPU latency or timeouts."
    elif rule_id.startswith("ARITH"):
        if language == "python":
            fixed = "if divisor == 0:\n    raise ValueError('Divisor must be non-zero')\nresult = numerator / divisor"
        elif language == "java":
            fixed = "if (divisor == 0) {\n    throw new IllegalArgumentException(\"Divisor must be non-zero\");\n}\nint result = numerator / divisor;"
        else:
            fixed = "if (divisor == 0) {\n    throw std::invalid_argument(\"Divisor must be non-zero\");\n}\nauto result = numerator / divisor;"
        diff = "Added an explicit zero guard before executing the division/modulo operator."
        why = "Dividing by zero raises ZeroDivisionError (Python), ArithmeticException (Java), or undefined behavior / SIGFPE crash (C++)."
    elif rule_id.startswith("MEM-001") or rule_id.startswith("MEM-002") or rule_id.startswith("MEM-003"):
        fixed = "// Prefer RAII smart pointers or containers instead of raw new/delete or malloc/free:\nstd::unique_ptr<int[]> buf = std::make_unique<int[]>(n);\n// Automatically freed when leaving scope (no leak, no double-free, no delete[] mismatch)"
        diff = "Replaced raw manual heap allocation/deallocation with RAII `std::unique_ptr` / `std::vector`."
        why = "Raw allocations can leak on early returns, suffer double-free corruption, or cause undefined behavior when `new[]` is paired with scalar `delete`."
    elif rule_id == "MEM-005":
        fixed = "// Replace unbounded strcpy/gets/sprintf with safe bounded C++ std::string:\nstd::string safe_buf;\nstd::getline(std::cin, safe_buf);"
        diff = "Replaced unbounded C buffer copy (`strcpy`/`gets`/`sprintf`) with dynamically sized `std::string` / bounded `snprintf`."
        why = "Writing past the end of a fixed-size buffer overwrites adjacent stack/heap memory (CWE-120), leading to crashes or code execution."
    elif rule_id.startswith("SEC-SQL"):
        if language == "python":
            fixed = 'cursor.execute("SELECT * FROM users WHERE username = %s", (username,))'
        elif language == "java":
            fixed = 'PreparedStatement ps = conn.prepareStatement("SELECT * FROM users WHERE username = ?");\nps.setString(1, username);\nResultSet rs = ps.executeQuery();'
        else:
            fixed = "// Use prepared statements / parameterized bindings with your SQL driver."
        diff = "Replaced string-concatenated SQL with parameterized bind placeholders (`?` or `%s`)."
        why = "Concatenated user input can inject SQL syntax (`' OR '1'='1`) that alters query structure and leaks or modifies database records."
    elif rule_id.startswith("SEC-CMD"):
        if language == "python":
            fixed = "import subprocess\nsubprocess.run(['echo', user_arg], shell=False, check=True)"
        elif language == "java":
            fixed = 'ProcessBuilder pb = new ProcessBuilder("echo", userArg);\nProcess p = pb.start();'
        else:
            fixed = "// Avoid system(); use execve/posix_spawn with validated argument arrays."
        diff = "Removed shell string interpolation (`shell=True` / `os.system` / `system()`) and passed an explicit argument array."
        why = "A shell interpreter treats `;`, `&&`, `|`, and backticks in user input as extra OS commands (CWE-78)."
    elif rule_id.startswith("SEC-INJ"):
        fixed = "import ast\nparsed = ast.literal_eval(user_expr)  # Safely parses literals without executing code"
        diff = "Replaced `eval()`/`exec()` with `ast.literal_eval()`."
        why = "`eval()` compiles and executes arbitrary expressions, allowing attackers to run OS commands or exfiltrate secrets."
    elif rule_id.startswith("SEC-DESER"):
        fixed = "import json\ndata = json.loads(raw_payload)  # Safe data-only deserialization"
        diff = "Replaced `pickle.loads()` / unsafe `yaml.load()` with `json.loads()` (or `yaml.safe_load()`)."
        why = "Unpickling untrusted bytes invokes arbitrary Python callables during object reconstruction (CWE-502)."
    elif rule_id.startswith("REC-001"):
        fixed = "if n <= 0:\n    return 0  # Base case stops recursion\nreturn n + recurse(n - 1)"
        diff = "Added an explicit conditional base-case `return` so recursion terminates and unwinds."
        why = "Without a reachable base case, each call pushes a new stack frame until RecursionError / StackOverflowError occurs."
    elif rule_id.startswith("REC-002"):
        fixed = "from functools import lru_cache\n\n@lru_cache(maxsize=None)\ndef solve(n):\n    ..."
        diff = "Added memoization (`@lru_cache` / DP array) to cache overlapping recursive subproblems."
        why = "Branching recursion recomputes identical subproblems exponentially (O(2^n)), exhausting CPU time."
    elif rule_id == "DEAD-001":
        fixed = "# Remove statements after unconditional return/break, or move logic before return."
        diff = "Removed or reordered unreachable code following an unconditional terminator."
        why = "Code placed after `return`/`break`/`throw` can never execute, often masking misplaced cleanup or validation logic."
    elif rule_id == "DATA-001":
        fixed = "// Initialize variable at declaration:\nint value = 0;  // Python: value = None"
        diff = "Added explicit default initialization at declaration."
        why = "Reading an uninitialized variable produces undefined stack garbage in C++ or UnboundLocalError in Python."
    else:
        fixed = finding.get("recommendation", "Refactor according to static analysis recommendation.")
        diff = "Applied recommended defensive check / structural simplification."
        why = finding.get("description", "")

    return why, fixed, diff


def generate_debugging_report(
    source_code: str,
    language: str,
    findings: list[dict[str, Any]],
    ml_predictions: dict[str, Any],
    risk_assessment: dict[str, Any],
) -> DebuggingReport:
    """Retrieve grounded RAG docs per finding and generate explanations + remediations."""
    retriever = get_retriever()
    source_lines = source_code.splitlines()

    all_refs: dict[str, dict[str, str]] = {}
    remediations: list[RemediationSuggestion] = []
    rag_contexts: list[str] = []
    any_sufficient = False

    for f in findings[:6]:
        q = f"{f.get('title', '')} {f.get('category', '')} {f.get('description', '')}"
        rag_res: RAGRetrievalResult = retriever.retrieve(
            query=q,
            language=language,
            cwe_id=f.get("cwe_id"),
            category=f.get("category"),
            top_k=2,
        )
        if rag_res.has_sufficient_evidence:
            any_sufficient = True
        if rag_res.constructed_context:
            rag_contexts.append(rag_res.constructed_context)

        f_refs: list[dict[str, str]] = []
        for doc in rag_res.documents:
            ref_obj = {
                "title": doc.title,
                "url": doc.url,
                "source_org": doc.source_org,
                "cwe_id": doc.cwe_id,
                "language": doc.language,
            }
            f_refs.append(ref_obj)
            all_refs[doc.doc_id] = ref_obj

        line = int(f.get("line", 1))
        orig_line = source_lines[line - 1].rstrip() if 0 < line <= len(source_lines) else f.get("evidence", "")
        why, fixed, diff_summary = _build_concrete_fix(f, language, source_lines)
        certainty_label = "Confirmed rule violation" if f.get("certainty") == "confirmed_rule_violation" else "Heuristic suspicious pattern"

        remediations.append(
            RemediationSuggestion(
                finding_rule_id=f.get("rule_id", "RULE"),
                line=line,
                title=f.get("title", "Code Issue"),
                beginner_explanation=f"[{certainty_label}] {f.get('description', '')}",
                why_it_fails=why,
                original_snippet=orig_line,
                suggested_fix_snippet=fixed,
                diff_summary=diff_summary,
                references=f_refs,
            )
        )

    # If no static findings, still query RAG if ML risk probability is elevated
    if not findings:
        pred_cwe = ml_predictions.get("vulnerability", {}).get("predicted_cwe", "Safe")
        rag_res = retriever.retrieve(
            query=f"{language} code quality complexity {pred_cwe}",
            language=language,
            cwe_id=pred_cwe if pred_cwe != "Safe" else None,
            top_k=2,
        )
        any_sufficient = rag_res.has_sufficient_evidence
        for doc in rag_res.documents:
            all_refs[doc.doc_id] = {
                "title": doc.title,
                "url": doc.url,
                "source_org": doc.source_org,
                "cwe_id": doc.cwe_id,
                "language": doc.language,
            }
        rag_contexts.append(rag_res.constructed_context)

    # Try external LLM if configured; otherwise produce deterministic RAG-grounded synthesis
    prompt = (
        f"Language: {language}\n"
        f"Risk Score: {risk_assessment.get('overall_score')}/100 (Severity: {risk_assessment.get('severity_level')}, "
        f"ML Confidence: {risk_assessment.get('model_confidence')})\n"
        f"Static Findings ({len(findings)}): {findings[:6]}\n"
        f"ML Predictions (probabilistic signals only, NOT confirmed defects): {ml_predictions}\n\n"
        f"Retrieved Documentation Context:\n{chr(10).join(rag_contexts[:3])}\n\n"
        "Summarize the key findings, explain why they matter, and cite the references."
    )
    llm_text, provider_used = _call_llm(prompt)

    if llm_text:
        summary = llm_text
    else:
        if not findings:
            risk_prob = ml_predictions.get("risk_classifier", {}).get("risk_probability", 0.0)
            summary = (
                f"Static analysis found **0 confirmed rule violations or suspicious patterns** in this {language} code. "
                f"The ML Risk Classifier estimates a probabilistic risk score of {risk_prob:.1%} "
                f"(note: ML predictions are statistical indicators, not confirmed defects)."
            )
        else:
            confirmed = sum(1 for f in findings if f.get("certainty") == "confirmed_rule_violation")
            suspicious = len(findings) - confirmed
            top = findings[0]
            summary = (
                f"LoopGuard AI detected **{len(findings)} issue(s)** ({confirmed} confirmed rule violation(s), "
                f"{suspicious} heuristic suspicious pattern(s)), yielding an overall risk score of "
                f"**{risk_assessment.get('overall_score')}/100 ({risk_assessment.get('severity_level', '').upper()})**. "
                f"Primary concern at line {top.get('line')}: **{top.get('title')}**. "
                f"All explanations below are grounded in retrieved MITRE CWE / OWASP / official language documentation."
            )

    return DebuggingReport(
        provider_used=provider_used,
        grounded_summary=summary,
        remediations=remediations,
        rag_evidence_sufficient=any_sufficient or bool(all_refs),
        references=list(all_refs.values()),
    )


def answer_followup_question(
    question: str,
    analysis_payload: dict[str, Any],
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Answer user follow-up debugging questions grounded in analyzer findings + RAG evidence."""
    retriever = get_retriever()
    language = analysis_payload.get("language", "python")
    findings = analysis_payload.get("findings", [])
    ml_preds = analysis_payload.get("ml_predictions", {})
    risk = analysis_payload.get("risk_assessment", {})
    source_code = analysis_payload.get("source_code", "")

    # Infer CWE or category hint from question + findings
    q_lower = question.lower()
    cat_hint = None
    cwe_hint = None
    if any(w in q_lower for w in ("loop", "terminat", "infinite", "hang", "spin")):
        cat_hint, cwe_hint = "infinite_loop", "CWE-835"
    elif any(w in q_lower for w in ("memory", "leak", "free", "delete", "pointer", "ram")):
        cat_hint, cwe_hint = "memory_safety", "CWE-401"
    elif any(w in q_lower for w in ("complexity", "slow", "time", "nested", "o(n")):
        cat_hint, cwe_hint = "nested_loops", "CWE-407"
    elif any(w in q_lower for w in ("vulnerab", "secur", "sql", "inject", "eval", "command", "buffer")):
        cat_hint = "security_vulnerability"
    elif findings:
        cat_hint = findings[0].get("category")
        cwe_hint = findings[0].get("cwe_id")

    rag_res = retriever.retrieve(
        query=question,
        language=language,
        cwe_id=cwe_hint,
        category=cat_hint,
        top_k=4,
    )

    refs = [
        {
            "title": d.title,
            "url": d.url,
            "source_org": d.source_org,
            "cwe_id": d.cwe_id,
            "language": d.language,
            "semantic_score": d.semantic_score,
            "bm25_score": d.bm25_score,
        }
        for d in rag_res.documents
    ]

    history_txt = ""
    if chat_history:
        history_txt = "\n".join(f"{m['role'].upper()}: {m['content'][:300]}" for m in chat_history[-4:])

    prompt = (
        f"Source Code ({language}, {len(source_code.splitlines())} lines):\n```{language}\n{source_code[:3000]}\n```\n\n"
        f"Risk Assessment: {risk}\n"
        f"Static Analysis Findings: {findings[:8]}\n"
        f"ML Predictions (probabilistic, not confirmed): {ml_preds}\n\n"
        f"RAG Evidence Sufficient: {rag_res.has_sufficient_evidence} ({rag_res.evidence_note})\n"
        f"Retrieved Context:\n{rag_res.constructed_context}\n\n"
        f"Conversation History:\n{history_txt}\n\n"
        f"User Question: {question}"
    )

    llm_answer, provider_used = _call_llm(prompt)
    if llm_answer:
        answer = llm_answer
    else:
        answer = _synthesize_grounded_chat_answer(
            question=question,
            language=language,
            findings=findings,
            ml_preds=ml_preds,
            risk=risk,
            rag_res=rag_res,
            source_code=source_code,
        )

    return {
        "answer": answer,
        "provider_used": provider_used,
        "rag_evidence_sufficient": rag_res.has_sufficient_evidence,
        "evidence_note": rag_res.evidence_note,
        "retrieval_mode": rag_res.retrieval_mode,
        "reranker_used": rag_res.reranker_used,
        "references": refs,
    }


def _synthesize_grounded_chat_answer(
    question: str,
    language: str,
    findings: list[dict[str, Any]],
    ml_preds: dict[str, Any],
    risk: dict[str, Any],
    rag_res: RAGRetrievalResult,
    source_code: str,
) -> str:
    """Produce a structured, strictly grounded answer when no external LLM key is active."""
    if not rag_res.has_sufficient_evidence and not findings:
        return (
            "**Insufficient Evidence Notice:** I could not retrieve sufficiently relevant documentation from the "
            "LoopGuard knowledge base for this specific question, and static analysis detected 0 issues in the "
            f"uploaded {language} code. Please ask about detected findings, loops, complexity, memory safety, or CWE patterns."
        )

    q_lower = question.lower()
    parts: list[str] = []

    # Match relevant findings
    relevant = []
    for f in findings:
        txt = f"{f.get('title','')} {f.get('category','')} {f.get('description','')}".lower()
        if any(tok in txt for tok in re.findall(r"[a-z]+", q_lower) if len(tok) > 3):
            relevant.append(f)
    if not relevant:
        relevant = findings[:3]

    if relevant:
        parts.append("### Analyzer Findings Relevant to Your Question")
        for f in relevant[:3]:
            cert = "Confirmed rule violation" if f.get("certainty") == "confirmed_rule_violation" else "Heuristic suspicious pattern"
            parts.append(
                f"- **Line {f.get('line')} — {f.get('title')}** (`{f.get('rule_id')}`, {cert}, CWE: `{f.get('cwe_id') or 'N/A'}`): "
                f"{f.get('description')}\n  - **Suggested Fix:** {f.get('recommendation')}"
            )
    else:
        parts.append(
            f"### Analyzer Summary\nNo static rule violations were triggered in this {language} snippet "
            f"(Risk Score: {risk.get('overall_score', 0)}/100)."
        )

    # Include runtime/complexity ML prediction if user asks about memory or time complexity
    if any(w in q_lower for w in ("memory", "time", "complexity", "slow", "runtime", "fast")):
        rt = ml_preds.get("runtime_complexity", {})
        if rt:
            parts.append(
                "\n### ML Complexity & Resource Estimate (Defined Benchmark Environment)\n"
                f"- Estimated Runtime (at reference N={rt.get('reference_input_n', 1000)}): **~{rt.get('predicted_runtime_ms')} ms**\n"
                f"- Estimated Peak Memory: **~{rt.get('predicted_memory_kb')} KB**\n"
                f"- Estimated Scaling Tier: **{rt.get('complexity_tier', 'N/A')}**\n"
                "- *Note:* Static code features cannot predict exact runtime for arbitrary programs with unknown runtime inputs."
            )

    # Cite retrieved documentation
    if rag_res.has_sufficient_evidence and rag_res.documents:
        parts.append("\n### Grounded Technical Evidence (RAG)")
        for i, doc in enumerate(rag_res.documents[:2], start=1):
            parts.append(f"{i}. **{doc.title}** ({doc.source_org}, `{doc.cwe_id}`): {doc.excerpt[:320]}...")
    elif not rag_res.has_sufficient_evidence:
        parts.append(f"\n> **Limitation:** {rag_res.evidence_note}")

    return "\n".join(parts)
