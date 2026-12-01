$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path .git)) { git init }
if (-not (Test-Path .dvc)) { dvc init }
New-Item -ItemType Directory -Force dvc_storage | Out-Null
dvc remote add -d local_remote dvc_storage
dvc add data/processed/heart_cleaned.csv
dvc add models/heart_pipeline.joblib
dvc add models/heart_pipeline_v2.joblib
git add .gitignore requirements.txt pyproject.toml config.yaml README.md REQUIREMENTS_TRACEABILITY.md src tests scripts
git add .dvc/config data/processed/heart_cleaned.csv.dvc models/heart_pipeline.joblib.dvc models/heart_pipeline_v2.joblib.dvc
