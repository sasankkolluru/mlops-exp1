from pathlib import Path
import json
import argparse
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import PROJECT_ROOT, load_config
from .data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, clean_and_save, load_raw
from .features import engineer_features
from .validation import validate_dataframe


def build_pipeline(random_state: int, k_features: int) -> Pipeline:
    numeric = NUMERIC_COLUMNS + [
        "BP_Age_Ratio", "Cholesterol_Age_Ratio", "HeartRate_Age_Ratio",
        "HighBP_Flag", "HighCholesterol_Flag",
    ]
    categorical = CATEGORICAL_COLUMNS
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric),
        ("categorical", categorical_transformer, categorical),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("feature_selection", SelectKBest(
            score_func=mutual_info_classif,
            k=k_features,
        )),
        ("classifier", LogisticRegression(
            random_state=random_state,
            max_iter=2000,
        )),
    ])


def save_evaluation_plots(y_test, y_prob, y_pred, mi_scores, mi_names, reports: Path) -> dict:
    reports.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    cm_path = reports / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150); plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, y_prob):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(); fig.tight_layout()
    roc_path = reports / "roc_curve.png"
    fig.savefig(roc_path, dpi=150); plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    fig.tight_layout()
    pr_path = reports / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=150); plt.close(fig)

    order = np.argsort(mi_scores)[::-1][:min(len(mi_scores), 20)]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(np.array(mi_names)[order][::-1], np.array(mi_scores)[order][::-1])
    ax.set_xlabel("Mutual Information Score")
    fig.tight_layout()
    mi_path = reports / "feature_importance.png"
    fig.savefig(mi_path, dpi=150); plt.close(fig)
    return {
        "confusion_matrix": str(cm_path),
        "roc_curve": str(roc_path),
        "precision_recall_curve": str(pr_path),
        "feature_importance": str(mi_path),
    }


def train(version: str = "v1") -> dict:
    config = load_config()
    random_state = int(config["random_state"])
    k_features = int(config["selected_feature_count"])
    if version == "v2":
        k_features = 10
        config["model"]["param_grid"] = {
            "classifier__C": [0.05, 0.5, 2.0, 20.0],
            "classifier__penalty": ["l1", "l2"],
            "classifier__solver": ["liblinear"],
            "classifier__class_weight": [None, "balanced"],
        }
        config["model"]["artifact_path"] = "models/heart_pipeline_v2.joblib"

    raw = load_raw(PROJECT_ROOT / config["data"]["raw_path"])
    cleaned, cleaning_report = clean_and_save(
        raw,
        config["target_column"],
        PROJECT_ROOT / config["data"]["cleaned_path"],
        PROJECT_ROOT / f"reports/{version}_cleaning_report.json",
    )
    engineered = engineer_features(cleaned)
    validation = validate_dataframe(engineered, PROJECT_ROOT / f"reports/{version}_validation.json")
    if not validation["success"]:
        raise RuntimeError("Data validation failed")

    X = engineered.drop(columns=[config["target_column"], "original_target"], errors="ignore")
    y = engineered[config["target_column"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=float(config["test_size"]),
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_pipeline(random_state, k_features)
    cv = StratifiedKFold(
        n_splits=int(config["cv_splits"]),
        shuffle=True,
        random_state=random_state,
    )
    grid = GridSearchCV(
        pipeline,
        config["model"]["param_grid"],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    transformed = best.named_steps["preprocessor"].transform(X_train)
    mi_scores = mutual_info_classif(
        transformed,
        y_train,
        random_state=random_state,
    )
    feature_names = best.named_steps["preprocessor"].get_feature_names_out().tolist()
    mi_frame = pd.DataFrame({
        "feature": feature_names,
        "mutual_information": mi_scores,
    }).sort_values("mutual_information", ascending=False)
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    mi_frame.to_csv(reports / f"{version}_mutual_information.csv", index=False)
    plots = save_evaluation_plots(
        y_test, y_prob, y_pred,
        mi_scores, feature_names, reports,
    )
    (reports / f"{version}_classification_report.txt").write_text(
        classification_report(y_test, y_pred),
        encoding="utf-8",
    )

    artifact_path = PROJECT_ROOT / (
        config["model"]["artifact_path"] if version == "v1"
        else "models/heart_pipeline_v2.joblib"
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, artifact_path)
    cleaned_path = PROJECT_ROOT / config["data"]["cleaned_path"]

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    metadata = {
        "version": version,
        "artifact": str(artifact_path),
        "cleaning": cleaning_report,
        "validation": validation,
        "best_params": grid.best_params_,
        "best_cv_f1": grid.best_score_,
        "metrics": metrics,
        "selected_feature_count": k_features,
        "random_state": random_state,
        "test_size": config["test_size"],
        "cv_splits": config["cv_splits"],
        "plots": plots,
        "dataset_sha256": sha256(cleaned_path),
        "model_sha256": sha256(artifact_path),
    }
    (reports / f"{version}_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=version):
        mlflow.log_params({
            "algorithm": "LogisticRegression",
            "random_state": random_state,
            "test_size": config["test_size"],
            "cv_splits": config["cv_splits"],
            "selected_feature_count": k_features,
            "preprocessing": "ColumnTransformer+median/mode imputation+one-hot+standard scaling",
            "feature_engineering": "BP/Age, cholesterol/Age, heart-rate/Age, high-BP, high-cholesterol",
            **{str(k): str(v) for k, v in grid.best_params_.items()},
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(reports / f"{version}_classification_report.txt"))
        mlflow.log_artifact(str(reports / f"{version}_mutual_information.csv"))
        mlflow.log_artifact(str(reports / f"{version}_validation.json"))
        mlflow.log_artifact(str(reports / f"{version}_cleaning_report.json"))
        for plot in plots.values():
            mlflow.log_artifact(plot)
        mlflow.sklearn.log_model(
            best,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.feature_selection._mutual_info.mutual_info_classif",
            ],
        )

    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()
    train(args.version)
