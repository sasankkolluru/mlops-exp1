from pathlib import Path
import json
import pandas as pd


REQUIRED_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_raw(path: str | Path) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    data = pd.read_csv(data_path)
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return data


def clean_and_save(
    data: pd.DataFrame,
    target_column: str,
    cleaned_path: str | Path,
    report_path: str | Path,
) -> tuple[pd.DataFrame, dict]:
    original = data.copy()
    original_target = original[target_column].copy()
    if target_column == "target":
        original["original_target"] = original_target
        original[target_column] = (original[target_column] > 0).astype("int64")

    duplicate_count = int(original.duplicated().sum())
    cleaned = original.drop_duplicates().copy()

    missing_before = cleaned.isna().sum().to_dict()
    for column in NUMERIC_COLUMNS:
        if column in cleaned:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
    for column in CATEGORICAL_COLUMNS:
        if column in cleaned:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
            if cleaned[column].isna().any():
                cleaned[column] = cleaned[column].fillna(cleaned[column].mode().iloc[0])

    cleaned_path = Path(cleaned_path)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path, index=False)

    report = {
        "source_rows": len(original),
        "duplicates_removed": duplicate_count,
        "rows_after_duplicate_removal": len(cleaned),
        "missing_values_before_imputation": missing_before,
        "target_distribution": cleaned[target_column].value_counts().sort_index().to_dict(),
        "target_transformation": "target > 0 converted to 1; 0 remains 0",
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return cleaned, report
