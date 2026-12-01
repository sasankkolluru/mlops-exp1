import numpy as np
import pandas as pd


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    age = pd.to_numeric(result["age"], errors="coerce")
    trestbps = pd.to_numeric(result["trestbps"], errors="coerce")
    chol = pd.to_numeric(result["chol"], errors="coerce")
    thalach = pd.to_numeric(result["thalach"], errors="coerce")

    valid_age = age.where(age > 0)
    result["BP_Age_Ratio"] = trestbps.div(valid_age).replace([np.inf, -np.inf], np.nan)
    result["Cholesterol_Age_Ratio"] = chol.div(valid_age).replace([np.inf, -np.inf], np.nan)
    result["HeartRate_Age_Ratio"] = thalach.div(valid_age).replace([np.inf, -np.inf], np.nan)
    result["HighBP_Flag"] = (trestbps >= 140).astype("int64")
    result["HighCholesterol_Flag"] = (chol >= 240).astype("int64")

    for column in ["BP_Age_Ratio", "Cholesterol_Age_Ratio", "HeartRate_Age_Ratio"]:
        result[column] = result[column].fillna(result[column].median())
    return result
