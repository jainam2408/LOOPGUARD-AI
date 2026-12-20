"""Runtime ML inference wrapper loading trained Scikit-Learn, XGBoost, and calibration artifacts."""

from __future__ import annotations

import json
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.config import get_settings
from backend.feature_extraction.extractor import FEATURE_NAMES, vectorize_features

logger = logging.getLogger("loopguard.ml")


class MLInferenceEngine:
    """Loads saved ML artifacts and serves calibrated predictions with feature explanations."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.models_dir = Path(self.settings.saved_models_dir)
        self._loaded = False
        self._models: dict[str, Any] = {}
        self._report: dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        req_files = [
            "risk_rf.joblib",
            "risk_xgb.joblib",
            "risk_logreg.joblib",
            "vuln_rf.joblib",
            "vuln_xgb.joblib",
            "vuln_label_encoder.joblib",
            "runtime_rf.joblib",
            "runtime_xgb.joblib",
            "memory_rf.joblib",
            "memory_xgb.joblib",
        ]
        missing = [f for f in req_files if not (self.models_dir / f).exists()]
        if missing:
            logger.info("ML artifacts missing (%s); running training pipeline...", missing)
            from ml.training.train_models import train_all_models

            train_all_models()

        for fname in req_files:
            key = fname.replace(".joblib", "")
            self._models[key] = joblib.load(self.models_dir / fname)

        report_path = self.models_dir / "model_report.json"
        if report_path.exists():
            self._report = json.loads(report_path.read_text(encoding="utf-8"))
        self._loaded = True

    def predict_all(self, features: dict[str, float], reference_input_n: int = 1000) -> dict[str, Any]:
        self.ensure_loaded()
        vec = np.array([vectorize_features(features, FEATURE_NAMES)], dtype=float)

        # Model 1: Calibrated Code Risk Classification
        p_rf = float(self._models["risk_rf"].predict_proba(vec)[0, 1])
        p_xgb = float(self._models["risk_xgb"].predict_proba(vec)[0, 1])
        p_lr = float(self._models["risk_logreg"].predict_proba(vec)[0, 1])
        # Weighted ensemble favoring tree models with higher PR-AUC
        p_risk = 0.45 * p_xgb + 0.40 * p_rf + 0.15 * p_lr
        agreement = 1.0 - abs(p_xgb - p_rf)
        margin = abs(2.0 * p_risk - 1.0)
        confidence = round(max(0.05, min(0.99, 0.55 * margin + 0.45 * agreement)), 3)

        risk_category = "High Risk" if p_risk >= 0.7 else ("Elevated Risk" if p_risk >= 0.45 else "Low Risk")

        # Model 2: Vulnerability / CWE Detection
        le = self._models["vuln_label_encoder"]
        classes = list(le.classes_)
        v_probs_rf = self._models["vuln_rf"].predict_proba(vec)[0]
        v_probs_xgb = self._models["vuln_xgb"].predict_proba(vec)[0]
        v_probs = 0.5 * v_probs_rf + 0.5 * v_probs_xgb
        top_idx = int(np.argmax(v_probs))
        pred_cwe = str(classes[top_idx])
        safe_idx = classes.index("Safe") if "Safe" in classes else -1
        vuln_prob = float(1.0 - v_probs[safe_idx]) if safe_idx >= 0 else float(np.max(v_probs))

        top_cwe_candidates = sorted(
            [{"cwe_category": c, "probability": round(float(p), 4)} for c, p in zip(classes, v_probs)],
            key=lambda x: x["probability"],
            reverse=True,
        )[:4]

        # Model 3: Runtime & Memory Regression under defined environment (reference N)
        log_n = math.log1p(reference_input_n)
        max_ld = float(features.get("max_loop_depth", 0.0))
        num_loops = float(features.get("num_loops", 0.0))
        work_proxy = log_n * max(1.0, max_ld) if num_loops > 0 else 0.0
        reg_vec = np.array(
            [[log_n, log_n * float(max_ld >= 2), log_n * float(max_ld >= 3), work_proxy] + vec[0].tolist()],
            dtype=float,
        )
        rt_log_rf = float(self._models["runtime_rf"].predict(reg_vec)[0])
        rt_log_xgb = float(self._models["runtime_xgb"].predict(reg_vec)[0])
        rt_ms = float(np.expm1(np.clip(0.5 * rt_log_rf + 0.5 * rt_log_xgb, 0.0, 12.0)))

        mem_rf = float(self._models["memory_rf"].predict(reg_vec)[0])
        mem_xgb = float(self._models["memory_xgb"].predict(reg_vec)[0])
        mem_kb = max(128.0, 0.5 * mem_rf + 0.5 * mem_xgb)

        if max_ld >= 3 or features.get("unbounded_recursion_signals", 0) > 0:
            complexity_tier = "O(n^3) or Unbounded / High Scaling Risk"
        elif max_ld == 2:
            complexity_tier = "O(n^2) Quadratic Scaling"
        elif max_ld == 1:
            complexity_tier = "O(n) Linear Scaling"
        else:
            complexity_tier = "O(1) Constant / Low Iteration"

        # Explainable feature attributions (local values paired with global RF importance)
        top_global = {item["feature"]: item["importance"] for item in self._report.get("model_1_code_risk", {}).get("top_features", [])}
        active_signals = []
        for fname in FEATURE_NAMES:
            val = float(features.get(fname, 0.0))
            if fname in top_global and val > 0:
                active_signals.append(
                    {
                        "feature": fname,
                        "value": round(val, 3),
                        "global_importance": top_global[fname],
                    }
                )
        active_signals.sort(key=lambda x: x["global_importance"], reverse=True)

        return {
            "risk_classifier": {
                "risk_probability": round(p_risk, 4),
                "rf_probability": round(p_rf, 4),
                "xgb_probability": round(p_xgb, 4),
                "logreg_probability": round(p_lr, 4),
                "predicted_label": risk_category,
                "model_confidence": confidence,
                "note": "Calibrated probabilistic ML output — indicates structural/pattern risk, not a deterministic proof.",
            },
            "vulnerability": {
                "predicted_cwe": pred_cwe,
                "vulnerability_probability": round(vuln_prob, 4),
                "top_candidates": top_cwe_candidates,
            },
            "runtime_complexity": {
                "reference_input_n": reference_input_n,
                "predicted_runtime_ms": round(rt_ms, 2),
                "predicted_memory_kb": round(mem_kb, 1),
                "complexity_tier": complexity_tier,
                "caveat": (
                    "Estimate conditioned on benchmark environment and reference N; "
                    "static features cannot predict exact runtime for arbitrary programs."
                ),
            },
            "top_contributing_features": active_signals[:8],
        }

    def get_performance_report(self) -> dict[str, Any]:
        self.ensure_loaded()
        out = dict(self._report)
        cb_path = self.models_dir / "codebert_report.json"
        if cb_path.exists():
            out["codebert_experiment"] = json.loads(cb_path.read_text(encoding="utf-8"))
        exp_path = self.models_dir / "experiments_results.json"
        if exp_path.exists():
            out["research_experiments"] = json.loads(exp_path.read_text(encoding="utf-8"))
        return out


@lru_cache(maxsize=1)
def get_ml_engine() -> MLInferenceEngine:
    return MLInferenceEngine()
