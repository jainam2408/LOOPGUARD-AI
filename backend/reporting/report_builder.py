"""Orchestrates Ingestion -> Tree-sitter IR -> Static Rules -> ML -> Risk Scoring -> RAG/LLM."""

from __future__ import annotations

import time
import uuid
from typing import Any

from backend.config import get_settings
from backend.feature_extraction.extractor import extract_features
from backend.ingestion.ingestor import IngestedSource, ingest_code
from backend.llm_engine.assistant import generate_debugging_report
from backend.ml_engine.predictor import get_ml_engine
from backend.parser.treesitter_parser import parse_to_unified_ir
from backend.risk_scoring.scorer import compute_risk_score
from backend.sandbox.runner import execute_in_sandbox
from backend.static_analysis.rules import run_static_analysis
from backend.static_analysis.semgrep_runner import run_semgrep_if_available


def analyze_ingested_source(
    ingested: IngestedSource,
    run_sandbox: bool = False,
    sandbox_stdin: str = "",
    reference_input_n: int = 1000,
) -> dict[str, Any]:
    """Run full LoopGuard AI pipeline on a validated IngestedSource."""
    t0 = time.perf_counter()
    settings = get_settings()

    # 1. Tree-sitter parse -> Unified IR
    ir = parse_to_unified_ir(
        source_code=ingested.source_code,
        language=ingested.language,
        filename=ingested.filename,
    )

    # 2. Static analysis (AST/CFG/Data-flow rules + optional Semgrep)
    static_findings = run_static_analysis(ir)
    semgrep_res = run_semgrep_if_available(ingested.source_code, ingested.language)
    combined_findings = static_findings + semgrep_res.get("findings", [])

    # 3. Unified feature extraction
    features = extract_features(ir)

    # 4. ML Inference (Models 1, 2, 3)
    ml_engine = get_ml_engine()
    ml_predictions = ml_engine.predict_all(features, reference_input_n=reference_input_n)

    # 5. Transparent Risk Scoring
    risk = compute_risk_score(
        findings=combined_findings,
        ml_risk_prob=ml_predictions["risk_classifier"]["risk_probability"],
        ml_vuln_prob=ml_predictions["vulnerability"]["vulnerability_probability"],
        ml_confidence=ml_predictions["risk_classifier"]["model_confidence"],
        predicted_cwe=ml_predictions["vulnerability"]["predicted_cwe"],
    )

    findings_dicts = [f.model_dump() for f in combined_findings]
    risk_dict = risk.model_dump()

    # 6. RAG Retrieval + Grounded Debugging Assistant Report
    debug_report = generate_debugging_report(
        source_code=ingested.source_code,
        language=ingested.language,
        findings=findings_dicts,
        ml_predictions=ml_predictions,
        risk_assessment=risk_dict,
    )

    # 7. Optional isolated sandbox execution (never on main server process)
    sandbox_payload = None
    if run_sandbox and settings.enable_sandbox_execution:
        sbx = execute_in_sandbox(
            source_code=ingested.source_code,
            language=ingested.language,
            stdin_data=sandbox_stdin,
            timeout_seconds=settings.sandbox_timeout_seconds,
            memory_mb=settings.sandbox_memory_mb,
        )
        sandbox_payload = sbx.model_dump()

    all_loops = list(ir.global_loops) + [lp for fn in ir.functions for lp in fn.loops]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "analysis_id": str(uuid.uuid4()),
        "filename": ingested.filename,
        "language": ingested.language,
        "language_confidence": ingested.language_confidence,
        "detection_method": ingested.detection_method,
        "source_code": ingested.source_code,
        "metrics": {
            "loc": ir.loc,
            "sloc": ir.sloc,
            "comment_lines": ir.comment_lines,
            "num_functions": len(ir.functions),
            "num_loops": len(all_loops),
            "max_loop_depth": int(features["max_loop_depth"]),
            "cyclomatic_complexity": int(features["cyclomatic_complexity"]),
            "cognitive_complexity": int(features["cognitive_complexity"]),
            "ast_node_count": ir.ast_summary.node_count,
            "ast_max_depth": ir.ast_summary.max_depth,
            "syntax_error_count": ir.ast_summary.syntax_error_count + ir.ast_summary.missing_node_count,
        },
        "ast_summary": ir.ast_summary.model_dump(),
        "functions": [
            {
                "name": fn.name,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "loc": fn.loc,
                "cyclomatic_complexity": fn.cyclomatic_complexity,
                "cognitive_complexity": fn.cognitive_complexity,
                "max_loop_depth": fn.max_loop_depth,
                "has_direct_recursion": fn.has_direct_recursion,
                "has_base_case_return": fn.has_base_case_return,
            }
            for fn in ir.functions
        ],
        "loops": [lp.model_dump() for lp in all_loops],
        "features": features,
        "findings": findings_dicts,
        "semgrep": {
            "available": semgrep_res["available"],
            "note": semgrep_res["note"],
        },
        "ml_predictions": ml_predictions,
        "risk_assessment": risk_dict,
        "debugging_report": debug_report.model_dump(),
        "sandbox_execution": sandbox_payload,
        "latency_ms": elapsed_ms,
    }


def analyze_code_snippet(
    source_code: str,
    filename: str | None = None,
    language: str | None = None,
    run_sandbox: bool = False,
    sandbox_stdin: str = "",
    reference_input_n: int = 1000,
) -> dict[str, Any]:
    ingested = ingest_code(source_code=source_code, filename=filename, language=language)
    return analyze_ingested_source(
        ingested=ingested,
        run_sandbox=run_sandbox,
        sandbox_stdin=sandbox_stdin,
        reference_input_n=reference_input_n,
    )
