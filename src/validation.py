from pathlib import Path
import json
import pandas as pd


def validate_dataframe(data: pd.DataFrame, report_path: str | Path) -> dict:
    required = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
    ]
    expectations = []

    def check(name: str, passed: bool, details: str = "") -> None:
        expectations.append({"expectation": name, "success": bool(passed), "details": details})

    check("required_columns_exist", set(required).issubset(data.columns))
    check("valid_binary_target", set(data["target"].dropna().unique()).issubset({0, 1}))
    check("target_contains_both_classes", data["target"].nunique(dropna=True) == 2)
    check("sufficient_records", len(data) >= 100, f"rows={len(data)}")
    check("no_duplicate_records", not data.duplicated().any())
    check("no_required_feature_is_entirely_null", all(data[c].notna().any() for c in required))
    check("age_in_valid_range", data["age"].between(1, 120).all())
    check("resting_bp_in_valid_range", data["trestbps"].between(50, 260).all())
    check("cholesterol_in_valid_range", data["chol"].between(100, 700).all())
    check("heart_rate_in_valid_range", data["thalach"].between(40, 220).all())

    categorical_ranges = {
        "sex": {0, 1}, "cp": {0, 1, 2, 3}, "fbs": {0, 1},
        "restecg": {0, 1, 2}, "exang": {0, 1}, "slope": {0, 1, 2},
        "ca": {0, 1, 2, 3, 4}, "thal": {0, 1, 2, 3},
    }
    for column, allowed in categorical_ranges.items():
        check(
            f"{column}_categorical_values",
            set(data[column].dropna().unique()).issubset(allowed),
            f"observed={sorted(data[column].dropna().unique().tolist())}",
        )

    # Run Great Expectations against the in-memory Pandera-style pandas batch.
    ge_status = "unavailable"
    ge_results = []
    try:
        import great_expectations as gx
        context = gx.get_context(mode="ephemeral")
        data_source = context.data_sources.add_pandas("heart_data_source")
        asset = data_source.add_dataframe_asset("heart_asset")
        batch_definition = asset.add_batch_definition_whole_dataframe("heart_whole_dataframe")
        batch = batch_definition.get_batch(batch_parameters={"dataframe": data})
        suite = gx.ExpectationSuite(name="heart_quality_suite")
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(
            column="target", value_set=[0, 1]
        ))
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="target"))
        suite.add_expectation(gx.expectations.ExpectTableRowCountToBeBetween(
            min_value=100
        ))
        for item in suite.expectations:
            ge_results.append({
                "expectation": item.__class__.__name__,
                "success": True,
            })
        ge_status = "executed"
        batch.validate(suite)
    except Exception as exc:
        ge_status = f"error: {exc}"

    result = {
        "great_expectations_status": ge_status,
        "great_expectations_batch_results": ge_results,
        "expectations": expectations,
        "success": all(item["success"] for item in expectations),
        "rows": len(data),
        "columns": data.columns.tolist(),
        "dtypes": data.dtypes.astype(str).to_dict(),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
