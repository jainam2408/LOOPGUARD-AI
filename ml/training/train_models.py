"""Train, calibrate, evaluate, and save Models 1, 2, and 3 for LoopGuard AI.

Follows strict ML discipline:
  - Project-group train/test splitting (GroupShuffleSplit by project_id / program_id) to prevent leakage.
  - Preprocessing scalers fitted ONLY on training splits.
  - Calibrated probabilities via CalibratedClassifierCV for Model 1.
  - Full classification & regression evaluation metrics saved to ml/saved_models/model_report.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from xgboost import XGBClassifier, XGBRegressor

from backend.config import BASE_DIR
from backend.feature_extraction.extractor import AGNOSTIC_FEATURE_NAMES, FEATURE_NAMES
from datasets.preprocessing.build_datasets import (
    PROCESSED_DIR,
    build_code_risk_dataset,
    build_measured_runtime_dataset,
)


SAVED_DIR = BASE_DIR / "ml" / "saved_models"


def _compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "false_positive_rate": round(fpr, 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"labels": ["Safe", "Risky"], "matrix": cm.tolist()},
    }


def _train_model1_risk(df: pd.DataFrame) -> dict[str, Any]:
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df["is_risky"].to_numpy(dtype=int)
    groups = df["project_id"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    models = {
        "logistic_regression": CalibratedClassifierCV(
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            cv=3,
            method="sigmoid",
        ),
        "random_forest": CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=180, max_depth=10, min_samples_leaf=2, random_state=42),
            cv=3,
            method="sigmoid",
        ),
        "xgboost": CalibratedClassifierCV(
            XGBClassifier(
                n_estimators=160,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=42,
            ),
            cv=3,
            method="sigmoid",
        ),
    }

    results: dict[str, Any] = {
        "dataset_split": {
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "train_projects": int(len(set(groups[train_idx]))),
            "test_projects": int(len(set(groups[test_idx]))),
            "zero_project_overlap": len(set(groups[train_idx]) & set(groups[test_idx])) == 0,
        },
        "models": {},
    }

    artifact_names = {
        "logistic_regression": "risk_logreg.joblib",
        "random_forest": "risk_rf.joblib",
        "xgboost": "risk_xgb.joblib",
    }

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        metrics = _compute_binary_metrics(y_test, probs)
        results["models"][name] = metrics
        joblib.dump(clf, SAVED_DIR / artifact_names[name])

    # Uncalibrated RF for clean feature importances
    rf_plain = RandomForestClassifier(n_estimators=180, max_depth=10, random_state=42)
    rf_plain.fit(X_train, y_train)
    imp = sorted(
        [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(FEATURE_NAMES, rf_plain.feature_importances_)],
        key=lambda x: x["importance"],
        reverse=True,
    )
    results["top_features"] = imp[:12]

    # Hypothesis H2: Cross-language generalization (Leave-One-Language-Out with AGNOSTIC_FEATURE_NAMES)
    X_ag = df[AGNOSTIC_FEATURE_NAMES].to_numpy(dtype=float)
    langs = df["language"].to_numpy()
    cross_lang: dict[str, Any] = {}
    for held_out in ("python", "java", "cpp"):
        tr_mask = langs != held_out
        te_mask = langs == held_out
        clf_h2 = RandomForestClassifier(n_estimators=180, max_depth=10, random_state=42)
        clf_h2.fit(X_ag[tr_mask], y[tr_mask])
        p_h2 = clf_h2.predict_proba(X_ag[te_mask])[:, 1]
        cross_lang[f"train_other_test_{held_out}"] = _compute_binary_metrics(y[te_mask], p_h2)
    results["cross_language_generalization_h2"] = cross_lang

    return results


def _train_model2_vulnerability(df: pd.DataFrame) -> dict[str, Any]:
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    le = LabelEncoder()
    y = le.fit_transform(df["cwe_category"].to_numpy())
    groups = df["project_id"].to_numpy()
    class_names = list(le.classes_)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    models = {
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
        "xgboost": XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=42,
        ),
    }

    results: dict[str, Any] = {"classes": class_names, "models": {}}
    safe_idx = class_names.index("Safe") if "Safe" in class_names else 0
    y_test_bin = (y_test != safe_idx).astype(int)
    Y_test_onehot = label_binarize(y_test, classes=list(range(len(class_names))))

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))

        # Binary vulnerability vs Safe FPR
        p_vuln = 1.0 - y_prob[:, safe_idx]
        y_pred_bin = (y_pred != safe_idx).astype(int)
        cm_bin = confusion_matrix(y_test_bin, y_pred_bin, labels=[0, 1])
        tn, fp, _, _ = cm_bin.ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        pr_auc_macro = float(average_precision_score(Y_test_onehot, y_prob, average="macro"))

        results["models"][name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "pr_auc_macro": round(pr_auc_macro, 4),
            "false_positive_rate_vs_safe": round(fpr, 4),
            "confusion_matrix": {"labels": class_names, "matrix": cm.tolist()},
        }
        art = "vuln_rf.joblib" if name == "random_forest" else "vuln_xgb.joblib"
        joblib.dump(clf, SAVED_DIR / art)

    joblib.dump(le, SAVED_DIR / "vuln_label_encoder.joblib")
    return results


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 4)}


def _train_model3_runtime_memory(rt_csv_path: Path) -> dict[str, Any]:
    df = pd.read_csv(rt_csv_path)
    reg_features = ["log_n", "n_sq_proxy", "n_cu_proxy", "work_log_proxy"] + FEATURE_NAMES

    df["log_n"] = np.log1p(df["input_size_n"].astype(float))
    df["n_sq_proxy"] = df["log_n"] * (df["max_loop_depth"].astype(float) >= 2).astype(float)
    df["n_cu_proxy"] = df["log_n"] * (df["max_loop_depth"].astype(float) >= 3).astype(float)
    df["work_log_proxy"] = np.where(
        df["num_loops"].astype(float) > 0,
        df["log_n"] * np.maximum(1.0, df["max_loop_depth"].astype(float)),
        0.0,
    )

    X = df[reg_features].to_numpy(dtype=float)
    y_rt = np.log1p(df["runtime_ms"].to_numpy(dtype=float))
    y_mem = df["peak_memory_kb"].to_numpy(dtype=float)
    groups = df["program_id"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    train_idx, test_idx = next(gss.split(X, y_rt, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_rt_tr, y_rt_te = y_rt[train_idx], y_rt[test_idx]
    y_mem_tr, y_mem_te = y_mem[train_idx], y_mem[test_idx]

    rt_models = {
        "random_forest_regressor": Pipeline([("scaler", StandardScaler()), ("reg", RandomForestRegressor(n_estimators=160, random_state=42))]),
        "xgboost_regressor": Pipeline([("scaler", StandardScaler()), ("reg", XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42))]),
    }
    mem_models = {
        "random_forest_regressor": Pipeline([("scaler", StandardScaler()), ("reg", RandomForestRegressor(n_estimators=160, random_state=42))]),
        "xgboost_regressor": Pipeline([("scaler", StandardScaler()), ("reg", XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42))]),
    }

    rt_metrics: dict[str, Any] = {}
    for name, reg in rt_models.items():
        reg.fit(X_train, y_rt_tr)
        pred_log = reg.predict(X_test)
        pred_ms = np.expm1(np.clip(pred_log, 0, 12))
        true_ms = np.expm1(y_rt_te)
        rt_metrics[name] = {
            "ms_scale": _regression_metrics(true_ms, pred_ms),
            "log_scale": _regression_metrics(y_rt_te, pred_log),
        }
        art = "runtime_rf.joblib" if "random_forest" in name else "runtime_xgb.joblib"
        joblib.dump(reg, SAVED_DIR / art)

    mem_metrics: dict[str, Any] = {}
    for name, reg in mem_models.items():
        reg.fit(X_train, y_mem_tr)
        pred_mem = reg.predict(X_test)
        mem_metrics[name] = _regression_metrics(y_mem_te, pred_mem)
        art = "memory_rf.joblib" if "random_forest" in name else "memory_xgb.joblib"
        joblib.dump(reg, SAVED_DIR / art)

    return {
        "measured_samples": int(len(df)),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "reg_features": reg_features,
        "environment_caveat": (
            "Trained on real isolated sandbox measurements across defined benchmark programs and input sizes N. "
            "Static features alone cannot predict exact runtime for arbitrary programs with unknown runtime inputs."
        ),
        "runtime_prediction": rt_metrics,
        "memory_prediction_kb": mem_metrics,
    }


def train_all_models() -> dict[str, Any]:
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    code_ds_path = PROCESSED_DIR / "code_risk_dataset.jsonl"
    if not code_ds_path.exists():
        code_ds_path = build_code_risk_dataset()

    rt_ds_path = PROCESSED_DIR / "runtime_complexity_dataset.csv"
    if not rt_ds_path.exists():
        rt_ds_path = build_measured_runtime_dataset()

    rows = [json.loads(line) for line in code_ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    flat_rows = []
    for r in rows:
        item = {
            "sample_id": r["sample_id"],
            "project_id": r["project_id"],
            "language": r["language"],
            "is_risky": r["is_risky"],
            "cwe_category": r["cwe_category"],
        }
        item.update(r["features"])
        flat_rows.append(item)
    df = pd.DataFrame(flat_rows)

    report = {
        "dataset_summary": {
            "total_code_samples": int(len(df)),
            "unique_projects": int(df["project_id"].nunique()),
            "languages": df["language"].value_counts().to_dict(),
            "risky_count": int(df["is_risky"].sum()),
            "safe_count": int((1 - df["is_risky"]).sum()),
            "cwe_distribution": df["cwe_category"].value_counts().to_dict(),
        },
        "model_1_code_risk": _train_model1_risk(df),
        "model_2_vulnerability_cwe": _train_model2_vulnerability(df),
        "model_3_runtime_memory": _train_model3_runtime_memory(rt_ds_path),
    }

    report_path = SAVED_DIR / "model_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = train_all_models()
    print(json.dumps(out, indent=2))
