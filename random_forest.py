"""
random_forest.py — Random Forest model for the ML pipeline.
Single-parameter verification run (n_estimators=100).
"""

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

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
#     "n_estimators": [50, 100, 200],
#     "max_depth":    [3, 5, 7, None],
#     "max_features": ["sqrt", "log2"],
#     "min_samples_split": [2, 5],
# }

# Single-combination verification grid:
PARAM_GRID = {
    "n_estimators": [100],
}


def run(X_train, X_val, X_test, y_train, y_val, y_test, dataset_stats):
    model_name = "Random Forest"
    t0 = time.time()

    X_tv = np.vstack([X_train, X_val])
    y_tv = np.concatenate([y_train, y_val])

    base = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(base, PARAM_GRID, cv=5, scoring="f1_weighted", n_jobs=-1)
    grid.fit(X_tv, y_tv)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    best_model.fit(X_train, y_train)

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

    # Feature-importance extra (informational)
    feat_importance = best_model.feature_importances_.tolist()
    extra = {"feature_importances_top10": sorted(
        enumerate(feat_importance), key=lambda x: -x[1])[:10]}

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

    return best_model, test_metrics, best_params


if __name__ == "__main__":
    X, y, feat_names, target_names = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y)
    stats = dataset_statistics(X_train, X_val, X_test, y_train, y_val, y_test, target_names)
    run(X_train, X_val, X_test, y_train, y_val, y_test, stats)
