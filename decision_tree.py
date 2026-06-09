"""
decision_tree.py — Decision Tree model for the ML pipeline.
Single-parameter verification run (max_depth=3).
"""

import time

from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from utils import (
    compute_metrics,
    dataset_statistics,
    print_results,
    save_best_model,
    save_report,
    stratified_split,
    load_dataset,
)

# ── Hyper-parameter grid ───────────────────────────────────────────────────────
# Full grid (uncomment for real tuning runs):
# PARAM_GRID = {
#     "max_depth":        [3, 5, 7, None],
#     "min_samples_split": [2, 5, 10],
#     "min_samples_leaf":  [1, 2, 4],
#     "criterion":        ["gini", "entropy"],
# }

# Single-combination verification grid:
PARAM_GRID = {
    "max_depth": [3],
}


def run(X_train, X_val, X_test, y_train, y_val, y_test, dataset_stats):
    model_name = "Decision Tree"
    t0 = time.time()

    # GridSearchCV uses train+val for cross-validation internally
    import numpy as np
    X_tv = np.vstack([X_train, X_val])
    y_tv = np.concatenate([y_train, y_val])

    base = DecisionTreeClassifier(random_state=42)
    grid = GridSearchCV(base, PARAM_GRID, cv=5, scoring="f1_weighted", n_jobs=-1)
    grid.fit(X_tv, y_tv)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    # Refit on train only so val metrics stay unseen
    best_model.fit(X_train, y_train)

    # ── Predictions ──────────────────────────────────────────────────────────
    train_pred  = best_model.predict(X_train)
    val_pred    = best_model.predict(X_val)
    test_pred   = best_model.predict(X_test)

    train_prob  = best_model.predict_proba(X_train)
    val_prob    = best_model.predict_proba(X_val)
    test_prob   = best_model.predict_proba(X_test)

    # ── Metrics ──────────────────────────────────────────────────────────────
    train_metrics = compute_metrics(y_train, train_pred, train_prob)
    val_metrics   = compute_metrics(y_val,   val_pred,   val_prob)
    test_metrics  = compute_metrics(y_test,  test_pred,  test_prob)

    exec_time = time.time() - t0

    # ── Persist ───────────────────────────────────────────────────────────────
    model_path  = save_best_model(best_model, model_name)
    report_path = save_report(
        model_name, best_params,
        train_metrics, val_metrics, test_metrics,
        dataset_stats, exec_time,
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
