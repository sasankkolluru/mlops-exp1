# Requirements Traceability

| Requirement | Implementation |
|---|---|
| Data loading and cleaning | `src/data.py` |
| Feature engineering | `src/features.py` |
| Mutual-information feature selection | `src/train.py` pipeline + `SelectKBest` |
| Grid-search logistic regression | `src/train.py` |
| Evaluation plots and reports | `src/train.py`, `reports/` |
| Great Expectations validation | `src/validation.py` |
| REST API | `src/api.py` |
| MLflow experiments | `src/train.py` |
| DVC/Git versioning | `scripts/setup_versioning.ps1`, `.dvc/` |
| Reproducible tests | `tests/test_project.py` |

## Verification status

- Unit tests: 4 passed.
- Great Expectations: executed successfully for both versions.
- v1 test metrics: accuracy 0.852459, precision 0.875, recall 0.848485,
  F1 0.861538, ROC-AUC 0.910173.
- v2 test metrics: accuracy 0.819672, precision 0.843750, recall 0.818182,
  F1 0.830769, ROC-AUC 0.887446.
- Superior model criterion: highest test F1, with ROC-AUC as tie-breaker.
- Registered model: `Heart_Disease_Logistic_Regression` version 1.
- Registry alias: `champion`.
- MLflow server: verified at `http://127.0.0.1:5000`.
- DVC rollback/restoration: v1, v2, and master verified.

Engineered features:

- `BP_Age_Ratio = trestbps / age`
- `Cholesterol_Age_Ratio = chol / age`
- `HeartRate_Age_Ratio = thalach / age`
- `HighBP_Flag = trestbps >= 140`
- `HighCholesterol_Flag = chol >= 240`
