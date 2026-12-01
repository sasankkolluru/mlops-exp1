from pathlib import Path
import pandas as pd

from src.data import load_raw, clean_and_save
from src.features import engineer_features
from src.validation import validate_dataframe
from src.train import build_pipeline


def test_cleaned_dataset_has_binary_target(tmp_path):
    raw = load_raw(Path("data/raw/heart.csv"))
    cleaned, report = clean_and_save(
        raw, "target", tmp_path / "clean.csv", tmp_path / "report.json"
    )
    assert set(cleaned["target"].unique()).issubset({0, 1})
    assert report["duplicates_removed"] > 0
    assert not cleaned.duplicated().any()


def test_feature_engineering_handles_valid_age():
    frame = pd.DataFrame([{
        "age": 50, "trestbps": 140, "chol": 240, "thalach": 150,
    }])
    result = engineer_features(frame)
    assert abs(result.loc[0, "BP_Age_Ratio"] - 2.8) < 1e-9
    assert abs(result.loc[0, "Cholesterol_Age_Ratio"] - 4.8) < 1e-9


def test_validation_reports_success(tmp_path):
    raw = load_raw(Path("data/raw/heart.csv"))
    cleaned, _ = clean_and_save(
        raw, "target", tmp_path / "clean.csv", tmp_path / "clean.json"
    )
    result = validate_dataframe(engineered_features(cleaned), tmp_path / "validation.json")
    assert result["success"]


def engineered_features(frame):
    return engineer_features(frame)


def test_pipeline_contains_selection_and_classifier():
    pipeline = build_pipeline(42, 12)
    assert "feature_selection" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
