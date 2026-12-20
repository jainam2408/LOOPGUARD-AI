"""Benchmark tests validating trained ML artifacts and anti-leakage guarantees."""

from __future__ import annotations

import json
from pathlib import Path

from backend.config import BASE_DIR


def test_trained_model_artifacts_and_metrics_exist():
    saved = BASE_DIR / "ml" / "saved_models"
    report_file = saved / "model_report.json"
    assert report_file.exists(), "Run `python -m ml.training.train_models` first."
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert report["model_1_code_risk"]["dataset_split"]["zero_project_overlap"] is True
    xgb = report["model_1_code_risk"]["models"]["xgboost"]
    assert xgb["f1_score"] >= 0.80
    assert xgb["pr_auc"] >= 0.85

    m3 = report["model_3_runtime_memory"]
    assert m3["measured_samples"] >= 20
