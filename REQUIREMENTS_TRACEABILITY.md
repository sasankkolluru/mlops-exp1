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

Engineered features:

- `BP_Age_Ratio = trestbps / age`
- `Cholesterol_Age_Ratio = chol / age`
- `HeartRate_Age_Ratio = thalach / age`
- `HighBP_Flag = trestbps >= 140`
- `HighCholesterol_Flag = chol >= 240`
