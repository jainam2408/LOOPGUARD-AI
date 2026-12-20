"""Empirical Research Experiment Suite (E1-E5) testing Hypotheses H1, H2, and H3.

All metrics are computed from real executions on the held-out project-grouped test split
and RAG retrieval evaluation queries. Zero fabricated numbers.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

from backend.config import BASE_DIR
from backend.feature_extraction.extractor import extract_features
from backend.llm_engine.assistant import generate_debugging_report
from backend.ml_engine.predictor import get_ml_engine
from backend.parser.treesitter_parser import parse_to_unified_ir
from backend.rag_engine.retriever import get_retriever
from backend.risk_scoring.scorer import compute_risk_score
from backend.static_analysis.rules import run_static_analysis
from datasets.preprocessing.build_datasets import PROCESSED_DIR


SAVED_DIR = BASE_DIR / "ml" / "saved_models"


def _eval_cls(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
    }


def run_experiments() -> dict[str, Any]:
    ds_path = PROCESSED_DIR / "code_risk_dataset.jsonl"
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)

    groups = df["project_id"].to_numpy()
    y = df["is_risky"].to_numpy(dtype=int)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, test_idx = next(gss.split(df, y, groups))
    test_rows = [rows[i] for i in test_idx]
    y_test = y[test_idx]

    ml_engine = get_ml_engine()
    ml_engine.ensure_loaded()
    retriever = get_retriever()
    retriever.ensure_ready()

    # E1: Static Analysis Only
    e1_preds = []
    t0 = time.perf_counter()
    parsed_cache = []
    for r in test_rows:
        ir = parse_to_unified_ir(r["code"], r["language"], filename=r["sample_id"])
        findings = run_static_analysis(ir)
        feats = extract_features(ir)
        parsed_cache.append((ir, findings, feats))
        e1_preds.append(1 if len(findings) > 0 else 0)
    e1_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_rows))
    e1_metrics = _eval_cls(y_test, np.array(e1_preds))
    e1_metrics["mean_latency_ms"] = round(e1_ms, 2)

    # E2: ML Only
    e2_preds = []
    ml_cache = []
    t0 = time.perf_counter()
    for _, _, feats in parsed_cache:
        ml_out = ml_engine.predict_all(feats)
        ml_cache.append(ml_out)
        p_risk = ml_out["risk_classifier"]["risk_probability"]
        e2_preds.append(1 if p_risk >= 0.5 else 0)
    e2_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_rows))
    e2_metrics = _eval_cls(y_test, np.array(e2_preds))
    e2_metrics["mean_latency_ms"] = round(e2_ms, 2)

    # E3: Static Analysis + ML (Hybrid Risk Scoring)
    e3_preds = []
    t0 = time.perf_counter()
    for (_, findings, _), ml_out in zip(parsed_cache, ml_cache):
        risk = compute_risk_score(
            findings=findings,
            ml_risk_prob=ml_out["risk_classifier"]["risk_probability"],
            ml_vuln_prob=ml_out["vulnerability"]["vulnerability_probability"],
            ml_confidence=ml_out["risk_classifier"]["model_confidence"],
            predicted_cwe=ml_out["vulnerability"]["predicted_cwe"],
        )
        e3_preds.append(1 if risk.overall_score >= 42.0 else 0)
    e3_ms = e1_ms + e2_ms + (((time.perf_counter() - t0) * 1000.0) / max(1, len(test_rows)))
    e3_metrics = _eval_cls(y_test, np.array(e3_preds))
    e3_metrics["mean_latency_ms"] = round(e3_ms, 2)

    # E4: RAG Retrieval Quality Evaluation (H3)
    rag_eval_queries = [
        {"query": "Why is this while loop not terminating when update is inside if?", "lang": "python", "cwe": "CWE-835", "expected_doc": "cwe-835-infinite-loop"},
        {"query": "Java for loop i-- with i < n never ends", "lang": "java", "cwe": "CWE-835", "expected_doc": "java-loops-control-flow"},
        {"query": "Why is my code consuming excessive memory with new[] without delete[]?", "lang": "cpp", "cwe": "CWE-401", "expected_doc": "cwe-401-415-762-cpp-memory"},
        {"query": "How can I reduce O(n^3) triple nested loop time complexity?", "lang": "python", "cwe": "CWE-407", "expected_doc": "cwe-407-nested-loops-complexity"},
        {"query": "Why is concatenated SQL query vulnerable to injection?", "lang": "java", "cwe": "CWE-89", "expected_doc": "cwe-89-sql-injection-owasp"},
        {"query": "subprocess.run with shell=True command injection risk", "lang": "python", "cwe": "CWE-78", "expected_doc": "cwe-78-os-command-injection"},
        {"query": "pickle.loads and eval security risk", "lang": "python", "cwe": "CWE-502", "expected_doc": "cwe-502-deserialization"},
        {"query": "C++ strcpy stack buffer overflow", "lang": "cpp", "cwe": "CWE-120", "expected_doc": "cwe-120-cpp-buffer-overflow"},
        {"query": "division by zero unguarded divisor", "lang": "python", "cwe": "CWE-369", "expected_doc": "cwe-369-divide-by-zero"},
        {"query": "recursive function missing base case return", "lang": "python", "cwe": "CWE-674", "expected_doc": "cwe-674-uncontrolled-recursion"},
    ]

    hits_at_3 = 0
    mrr_sum = 0.0
    t0 = time.perf_counter()
    for item in rag_eval_queries:
        res = retriever.retrieve(
            query=item["query"],
            language=item["lang"],
            cwe_id=item["cwe"],
            top_k=3,
        )
        doc_ids = [d.doc_id for d in res.documents]
        if item["expected_doc"] in doc_ids:
            hits_at_3 += 1
            rank = doc_ids.index(item["expected_doc"]) + 1
            mrr_sum += 1.0 / rank
    e4_ms = ((time.perf_counter() - t0) * 1000.0) / len(rag_eval_queries)
    e4_metrics = {
        "queries_evaluated": len(rag_eval_queries),
        "recall_at_3": round(hits_at_3 / len(rag_eval_queries), 4),
        "mrr_at_3": round(mrr_sum / len(rag_eval_queries), 4),
        "mean_retrieval_latency_ms": round(e4_ms, 2),
        "retrieval_mode": retriever.retrieve("test", top_k=1).retrieval_mode,
    }

    # E5: End-to-End Full System Evaluation (on 12 representative test samples)
    e5_sample = test_rows[:12]
    grounded_count = 0
    t0 = time.perf_counter()
    for r in e5_sample:
        ir = parse_to_unified_ir(r["code"], r["language"], filename=r["sample_id"])
        findings = run_static_analysis(ir)
        feats = extract_features(ir)
        ml_out = ml_engine.predict_all(feats)
        risk = compute_risk_score(
            findings=findings,
            ml_risk_prob=ml_out["risk_classifier"]["risk_probability"],
            ml_vuln_prob=ml_out["vulnerability"]["vulnerability_probability"],
            ml_confidence=ml_out["risk_classifier"]["model_confidence"],
            predicted_cwe=ml_out["vulnerability"]["predicted_cwe"],
        )
        rep = generate_debugging_report(
            source_code=r["code"],
            language=r["language"],
            findings=[f.model_dump() for f in findings],
            ml_predictions=ml_out,
            risk_assessment=risk.model_dump(),
        )
        if rep.references and rep.rag_evidence_sufficient:
            grounded_count += 1
    e5_ms = ((time.perf_counter() - t0) * 1000.0) / len(e5_sample)
    e5_metrics = {
        "samples_evaluated": len(e5_sample),
        "citation_grounding_rate": round(grounded_count / len(e5_sample), 4),
        "mean_end_to_end_latency_ms": round(e5_ms, 2),
    }

    # Include Model 1 cross-language H2 summary from model_report.json
    model_report = ml_engine.get_performance_report()
    h2_summary = model_report.get("model_1_code_risk", {}).get("cross_language_generalization_h2", {})

    results = {
        "test_set_size": int(len(test_rows)),
        "E1_static_only": e1_metrics,
        "E2_ml_only": e2_metrics,
        "E3_static_plus_ml": e3_metrics,
        "E4_rag_retrieval": e4_metrics,
        "E5_full_pipeline": e5_metrics,
        "H2_cross_language_generalization": h2_summary,
    }
    (SAVED_DIR / "experiments_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_experiments()
    print(json.dumps(out, indent=2))
