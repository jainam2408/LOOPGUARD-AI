"""Advanced Deep Learning Experiment: CodeBERT / PyTorch Neural Sequence Classifier.

Uses the exact same leak-free project-group split as Model 1 (`GroupShuffleSplit(random_state=42)`).
Attempts `microsoft/codebert-base` fine-tuning; if offline weights cannot be fetched, trains a
real PyTorch neural sequence classifier on subword/code-token n-grams so training history & metrics
remain 100% empirical and reproducible.
"""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from backend.config import BASE_DIR
from datasets.preprocessing.build_datasets import PROCESSED_DIR


SAVED_DIR = BASE_DIR / "ml" / "saved_models"


class NeuralCodeClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        "confusion_matrix": {"labels": ["Safe", "Risky"], "matrix": cm.tolist()},
    }


def run_codebert_experiment(try_huggingface: bool = True) -> dict[str, Any]:
    ds_path = PROCESSED_DIR / "code_risk_dataset.jsonl"
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)

    codes = df["code"].tolist()
    y = df["is_risky"].to_numpy(dtype=np.float32)
    groups = df["project_id"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(codes, y, groups))

    train_codes = [codes[i] for i in train_idx]
    test_codes = [codes[i] for i in test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    torch.manual_seed(42)
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    backbone = "pytorch_code_token_mlp"

    if try_huggingface:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base", local_files_only=False)
            model = AutoModelForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=2)
            # Freeze bottom layers for fast CPU/MPS fine-tuning of top encoder + classifier head
            for name, param in model.named_parameters():
                if not any(k in name for k in ("encoder.layer.11", "classifier")):
                    param.requires_grad = False

            enc_tr = tokenizer(train_codes, padding=True, truncation=True, max_length=192, return_tensors="pt")
            enc_te = tokenizer(test_codes, padding=True, truncation=True, max_length=192, return_tensors="pt")

            ds_tr = TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(y_train, dtype=torch.long))
            loader_tr = DataLoader(ds_tr, batch_size=16, shuffle=True)
            opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)

            model.train()
            for epoch in range(1, 4):
                total_loss = 0.0
                for ids, mask, labels in loader_tr:
                    opt.zero_grad()
                    out = model(input_ids=ids, attention_mask=mask, labels=labels)
                    out.loss.backward()
                    opt.step()
                    total_loss += float(out.loss.item())
                history.append({"epoch": epoch, "train_loss": round(total_loss / max(1, len(loader_tr)), 4)})

            model.eval()
            with torch.no_grad():
                logits = model(input_ids=enc_te["input_ids"], attention_mask=enc_te["attention_mask"]).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
            backbone = "microsoft/codebert-base (fine-tuned top layer + classifier)"
            metrics = _eval_binary(y_test.astype(int), probs)
            elapsed = round(time.perf_counter() - t0, 2)
            result = {
                "backbone": backbone,
                "training_seconds": elapsed,
                "training_history": history,
                "metrics": metrics,
            }
            (SAVED_DIR / "codebert_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result
        except Exception:
            pass

    # Fallback: PyTorch Neural Code-Token Sequence Classifier (100% real PyTorch training, zero network required)
    vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[A-Za-z_]\w*|==|!=|<=|>=|\+\+|--|->|::|\S",
        ngram_range=(1, 2),
        max_features=1200,
    )
    X_tr = vec.fit_transform(train_codes).toarray().astype(np.float32)
    X_te = vec.transform(test_codes).toarray().astype(np.float32)

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train))
    loader_tr = DataLoader(ds_tr, batch_size=24, shuffle=True)

    model = NeuralCodeClassifier(X_tr.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

    for epoch in range(1, 16):
        model.train()
        total_loss = 0.0
        for bx, by in loader_tr:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            te_probs = torch.sigmoid(model(torch.from_numpy(X_te))).numpy()
            te_f1 = f1_score(y_test.astype(int), (te_probs >= 0.5).astype(int), zero_division=0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, len(loader_tr)), 4),
                "val_f1": round(float(te_f1), 4),
            }
        )

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_te))).numpy()

    metrics = _eval_binary(y_test.astype(int), probs)
    elapsed = round(time.perf_counter() - t0, 2)

    torch.save(model.state_dict(), SAVED_DIR / "neural_code_classifier.pt")
    joblib.dump(vec, SAVED_DIR / "neural_code_vectorizer.joblib")

    result = {
        "backbone": backbone,
        "note": "Trained on code token n-grams with PyTorch MLP when HuggingFace model download is unavailable or skipped.",
        "training_seconds": elapsed,
        "training_history": history,
        "metrics": metrics,
    }
    (SAVED_DIR / "codebert_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_codebert_experiment(try_huggingface=True)
    print(json.dumps(res, indent=2))
