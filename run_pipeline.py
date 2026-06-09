"""
run_pipeline.py — Orchestrates the full ML pipeline.

Usage:
    python run_pipeline.py

Runs Decision Tree → Random Forest → XGBoost in sequence,
then prints a leaderboard and saves the overall best model.
"""

import json
import os

import decision_tree
import random_forest
import xgboost_model
from utils import (
    BEST_MODEL_DIR,
    dataset_statistics,
    load_dataset,
    save_best_model,
    stratified_split,
)

# ── Load & split data ──────────────────────────────────────────────────────────
print("\n[Pipeline] Loading dataset …")
X, y, feat_names, target_names = load_dataset()
X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y)
dataset_stats = dataset_statistics(
    X_train, X_val, X_test, y_train, y_val, y_test, target_names
)

print(f"  Total samples  : {dataset_stats['total_samples']}")
print(f"  Train / Val / Test : "
      f"{dataset_stats['train_samples']} / "
      f"{dataset_stats['val_samples']} / "
      f"{dataset_stats['test_samples']}")
print(f"  Features       : {dataset_stats['num_features']}")

# ── Run each model ─────────────────────────────────────────────────────────────
results = {}

print("\n[Pipeline] Running Decision Tree …")
dt_model, dt_metrics, dt_params = decision_tree.run(
    X_train, X_val, X_test, y_train, y_val, y_test, dataset_stats)
results["Decision Tree"] = {"model": dt_model, "metrics": dt_metrics, "params": dt_params}

print("\n[Pipeline] Running Random Forest …")
rf_model, rf_metrics, rf_params = random_forest.run(
    X_train, X_val, X_test, y_train, y_val, y_test, dataset_stats)
results["Random Forest"] = {"model": rf_model, "metrics": rf_metrics, "params": rf_params}

print("\n[Pipeline] Running XGBoost …")
xgb_model, xgb_metrics, xgb_params = xgboost_model.run(
    X_train, X_val, X_test, y_train, y_val, y_test, dataset_stats)
results["XGBoost"] = {"model": xgb_model, "metrics": xgb_metrics, "params": xgb_params}

# ── Leaderboard ────────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  LEADERBOARD  (sorted by Test F1)")
print("=" * 62)
ranked = sorted(results.items(), key=lambda kv: kv[1]["metrics"]["f1_score"], reverse=True)
for rank, (name, info) in enumerate(ranked, 1):
    m = info["metrics"]
    print(f"  #{rank}  {name:<18}  "
          f"Acc={m['accuracy']:.4f}  "
          f"F1={m['f1_score']:.4f}  "
          f"AUC={m.get('roc_auc') or 0:.4f}")

# ── Save overall best model ────────────────────────────────────────────────────
best_name, best_info = ranked[0]
path = save_best_model(best_info["model"], f"BEST_{best_name}")
print(f"\n  Overall best model : {best_name}")
print(f"  Saved to           : {path}")
print("=" * 62 + "\n")
