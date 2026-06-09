# Modular Machine Learning Pipeline

A clean, modular ML pipeline that trains and evaluates **Decision Tree**, **Random Forest**, and **Gradient Boosting (XGBoost-compatible)** classifiers on the Breast Cancer Wisconsin dataset. Each model run produces a timestamped JSON report and a saved model artifact.

---

## Project Structure

```
ml-pipeline/
├── run_pipeline.py       # Entry point — runs all three models in sequence
├── utils.py              # Shared helpers: data loading, splitting, metrics, reporting
├── decision_tree.py      # Decision Tree module
├── random_forest.py      # Random Forest module
├── xgboost_model.py      # Gradient Boosting module (XGBoost-compatible)
├── README.md
└── data/
    ├── *_Decision_Tree.json     # Timestamped JSON reports
    ├── *_Random_Forest.json
    ├── *_XGBoost.json
    └── best_model/
        ├── decision_tree.joblib
        ├── random_forest.joblib
        ├── xgboost.joblib
        └── best_<model>.joblib  # Overall best model
```

---

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**  
Built into `sklearn.datasets` — no download needed.

| Split      | Samples | Strategy    |
|------------|---------|-------------|
| Train      | 341 (60%) | Stratified |
| Validation | 114 (20%) | Stratified |
| Test       | 114 (20%) | Stratified |

- Features: 30 numeric
- Classes: `malignant` (212) / `benign` (357)

---

## Models & Hyperparameters

All models use `GridSearchCV` (5-fold cross-validation). The current config runs a **single verification combination**. Full grids are included in each file — just uncomment to enable.

| Model | Verification Param | Full Grid (commented out) |
|-------|-------------------|--------------------------|
| Decision Tree | `max_depth=3` | depth, split, leaf, criterion |
| Random Forest | `n_estimators=100` | estimators, depth, features |
| Gradient Boosting | `n_estimators=100, lr=0.1` | estimators, lr, depth, subsample |

---

## Metrics

Every model is evaluated on train, validation, and test splits:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Training & Validation loss curves (Gradient Boosting)

---

## Verification Run Results

| Rank | Model | Accuracy | F1 | ROC-AUC |
|------|-------|----------|----|---------|
| 🥇 1 | Random Forest | 0.9474 | **0.9583** | 0.9917 |
| 🥈 2 | Decision Tree | 0.9386 | 0.9510 | 0.9547 |
| 🥉 3 | Gradient Boosting | 0.9298 | 0.9444 | 0.9907 |

---

## Installation

```bash
pip install scikit-learn joblib numpy
```

> **XGBoost (optional):** To use the native XGBoost backend, install it with `pip install xgboost` and update the import in `xgboost_model.py` as noted in the file comments.

---

## Usage

**Run the full pipeline:**
```bash
python run_pipeline.py
```

**Run a single model:**
```bash
python decision_tree.py
python random_forest.py
python xgboost_model.py
```

**In Spyder:**
1. Open `run_pipeline.py`
2. Set the working directory to the `ml-pipeline` folder
3. Press **F5** or type `%run run_pipeline.py` in the IPython console

---

## Output Artifacts

Each run saves:
- `data/{timestamp}_{model_name}.json` — full metrics report including parameters, all split metrics, confusion matrix, loss curves, dataset stats, and execution time
- `data/best_model/{model_name}.joblib` — trained model (loadable with `joblib.load()`)
- `data/best_model/best_{model_name}.joblib` — overall best model across all three

---

## Enabling Full Hyperparameter Tuning

In each model file, the full `PARAM_GRID` is already written but commented out. To enable:

1. Open the model file (e.g. `random_forest.py`)
2. Comment out the single-combination `PARAM_GRID`
3. Uncomment the full `PARAM_GRID` block above it
4. Rerun — each run creates new timestamped files so nothing is overwritten

---

## Loading a Saved Model

```python
import joblib

model = joblib.load("data/best_model/best_random_forest.joblib")
predictions = model.predict(X_test)
```
