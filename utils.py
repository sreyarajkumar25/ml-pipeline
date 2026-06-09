"""
utils.py — Shared helpers for the ML pipeline.
Covers: data loading, stratified splits, metric computation,
JSON reporting, and model persistence.
"""

import json
import os
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

# ── Directory constants ────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
BEST_MODEL_DIR = os.path.join(DATA_DIR, "best_model")
os.makedirs(BEST_MODEL_DIR, exist_ok=True)


# ── Data helpers ───────────────────────────────────────────────────────────────

def load_dataset():
    """
    Load the breast-cancer dataset and return X, y plus feature/target names.
    Swap this function to plug in any other dataset.
    """
    dataset = load_breast_cancer()
    X, y = dataset.data, dataset.target
    return X, y, dataset.feature_names.tolist(), dataset.target_names.tolist()


def stratified_split(X, y, val_size=0.20, test_size=0.20, random_state=42):
    """
    Split X/y into train / validation / test with stratification.

    Sizes:
        train : 1 - val_size - test_size  (default 60 %)
        val   : val_size                   (default 20 %)
        test  : test_size                  (default 20 %)
    """
    # First cut: separate test from the rest
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    # Second cut: validation from the remaining data
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def dataset_statistics(X_train, X_val, X_test, y_train, y_val, y_test, target_names):
    """Return a dict summarising split sizes and class distribution."""
    def class_dist(y):
        unique, counts = np.unique(y, return_counts=True)
        return {target_names[int(u)]: int(c) for u, c in zip(unique, counts)}

    return {
        "total_samples": len(y_train) + len(y_val) + len(y_test),
        "train_samples": len(y_train),
        "val_samples": len(y_val),
        "test_samples": len(y_test),
        "num_features": X_train.shape[1],
        "train_class_distribution": class_dist(y_train),
        "val_class_distribution": class_dist(y_val),
        "test_class_distribution": class_dist(y_test),
    }


# ── Metric helpers ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_prob=None, target_names=None):
    """
    Compute classification metrics.  y_prob is the probability array
    returned by predict_proba (shape [n, n_classes]).
    """
    n_classes = len(np.unique(y_true))
    average = "binary" if n_classes == 2 else "macro"

    metrics = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1_score":  float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "roc_auc":   None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    if y_prob is not None:
        try:
            if n_classes == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                y_bin = label_binarize(y_true, classes=np.unique(y_true))
                metrics["roc_auc"] = float(roc_auc_score(y_bin, y_prob, multi_class="ovr"))
        except Exception:
            pass

    return metrics


# ── JSON reporting ─────────────────────────────────────────────────────────────

def save_report(model_name: str, params: dict, train_metrics: dict,
                val_metrics: dict, test_metrics: dict, dataset_stats: dict,
                execution_time: float, extra: dict = None) -> str:
    """
    Persist a JSON report and return the file path.
    Filename: data/{timestamp}_{model_name}.json
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{model_name.replace(' ', '_')}.json"
    filepath = os.path.join(DATA_DIR, filename)

    report = {
        "model_name":      model_name,
        "timestamp":       timestamp,
        "parameters":      params,
        "dataset_stats":   dataset_stats,
        "train_metrics":   train_metrics,
        "val_metrics":     val_metrics,
        "test_metrics":    test_metrics,
        "execution_time_s": round(execution_time, 4),
    }
    if extra:
        report.update(extra)

    with open(filepath, "w") as fh:
        json.dump(report, fh, indent=2)

    return filepath


# ── Model persistence ──────────────────────────────────────────────────────────

def save_best_model(model, model_name: str) -> str:
    """Save a fitted model with joblib; return the path."""
    safe_name = model_name.replace(" ", "_").lower()
    path = os.path.join(BEST_MODEL_DIR, f"{safe_name}.joblib")
    joblib.dump(model, path)
    return path


# ── Pretty terminal output ─────────────────────────────────────────────────────

def print_results(model_name: str, params: dict,
                  train_metrics: dict, val_metrics: dict, test_metrics: dict,
                  execution_time: float, report_path: str, model_path: str):
    """Print a nicely formatted summary to the terminal."""
    sep = "=" * 62

    def fmt_metrics(m: dict, title: str):
        lines = [f"  ── {title} ──"]
        lines.append(f"    Accuracy  : {m['accuracy']:.4f}")
        lines.append(f"    Precision : {m['precision']:.4f}")
        lines.append(f"    Recall    : {m['recall']:.4f}")
        lines.append(f"    F1 Score  : {m['f1_score']:.4f}")
        if m.get("roc_auc") is not None:
            lines.append(f"    ROC-AUC   : {m['roc_auc']:.4f}")
        return "\n".join(lines)

    print(f"\n{sep}")
    print(f"  MODEL : {model_name}")
    print(sep)
    print(f"  Parameters : {json.dumps(params, indent=4)}")
    print()
    print(fmt_metrics(train_metrics, "Train"))
    print()
    print(fmt_metrics(val_metrics, "Validation"))
    print()
    print(fmt_metrics(test_metrics, "Test"))
    print()
    print(f"  Confusion Matrix (Test):")
    for row in test_metrics["confusion_matrix"]:
        print(f"    {row}")
    print()
    print(f"  Execution time : {execution_time:.2f}s")
    print(f"  Report saved   : {report_path}")
    print(f"  Model saved    : {model_path}")
    print(sep)
