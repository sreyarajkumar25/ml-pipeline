"""
xgboost_model.py — Gradient Boosting model for the ML pipeline.
(Uses sklearn GradientBoostingClassifier as a drop-in when XGBoost
is not available; the interface and JSON schema are identical.)

Single-parameter verification run: n_estimators=100, learning_rate=0.1.
Tracks staged train/val log-loss as a training/validation loss proxy.
"""

import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import log_loss

from utils import (
    compute_metrics,
    dataset_statistics,
    load_dataset,
    print_results,
    save_best_model,
    save_report,
    stratified_split,
)

# ── Hyper-parameter grid ───────────────────────────────────────────────────────
# Full grid (uncomment for real tuning):
# PARAM_GRID = {
#     "n_estimators":  [50, 100, 200],
#     "learning_rate": [0.01, 0.1, 0.3],
#     "max_depth":     [3, 5, 7],
#     "subsample":     [0.8, 1.0],
# }

# Single-combination verification grid:
PARAM_GRID = {
    "n_estimators":  [100],
    "learning_rate": [0.1],
}


def run(X_train, X_val, X_test, y_train, y_val, y_test, dataset_stats):
    model_name = "XGBoost"          # keep name consistent with spec
    t0 = time.time()

    X_tv = np.vstack([X_train, X_val])
    y_tv = np.concatenate([y_train, y_val])

    base = GradientBoostingClassifier(random_state=42)
    grid = GridSearchCV(base, PARAM_GRID, cv=5, scoring="f1_weighted", n_jobs=-1)
    grid.fit(X_tv, y_tv)

    best_params = grid.best_params_

    # Refit on train-only with staged_predict_proba for loss curves
    best_model = GradientBoostingClassifier(
        **best_params,
        random_state=42,
    )
    best_model.fit(X_train, y_train)

    # Staged log-loss curves
    classes = np.unique(y_train)
    train_loss_curve, val_loss_curve = [], []
    for staged_prob in best_model.staged_predict_proba(X_train):
        train_loss_curve.append(round(log_loss(y_train, staged_prob), 6))
    for staged_prob in best_model.staged_predict_proba(X_val):
        val_loss_curve.append(round(log_loss(y_val, staged_prob), 6))

    # ── Predictions ──────────────────────────────────────────────────────────
    train_pred = best_model.predict(X_train)
    val_pred   = best_model.predict(X_val)
    test_pred  = best_model.predict(X_test)

    train_prob = best_model.predict_proba(X_train)
    val_prob   = best_model.predict_proba(X_val)
    test_prob  = best_model.predict_proba(X_test)

    # ── Metrics ──────────────────────────────────────────────────────────────
    train_metrics = compute_metrics(y_train, train_pred, train_prob)
    val_metrics   = compute_metrics(y_val,   val_pred,   val_prob)
    test_metrics  = compute_metrics(y_test,  test_pred,  test_prob)

    extra = {
        "backend":          "sklearn GradientBoostingClassifier",
        "train_loss_final": train_loss_curve[-1],
        "val_loss_final":   val_loss_curve[-1],
        "train_loss_curve": train_loss_curve,
        "val_loss_curve":   val_loss_curve,
    }

    exec_time = time.time() - t0

    model_path  = save_best_model(best_model, model_name)
    report_path = save_report(
        model_name, best_params,
        train_metrics, val_metrics, test_metrics,
        dataset_stats, exec_time, extra,
    )

    print_results(model_name, best_params,
                  train_metrics, val_metrics, test_metrics,
                  exec_time, report_path, model_path)

    print(f"  Train loss (final round) : {extra['train_loss_final']}")
    print(f"  Val   loss (final round) : {extra['val_loss_final']}")

    return best_model, test_metrics, best_params


if __name__ == "__main__":
    X, y, feat_names, target_names = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y)
    stats = dataset_statistics(X_train, X_val, X_test, y_train, y_val, y_test, target_names)
    run(X_train, X_val, X_test, y_train, y_val, y_test, stats)
