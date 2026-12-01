# Heart Disease Prediction MLOps Project

## Dataset

The project uses the Kaggle-hosted UCI Heart Disease dataset. The source file is
`data/raw/heart.csv`. The downloaded CSV has 1,025 rows and 14 columns. Duplicate
records are removed during training.

If Kaggle credentials are unavailable, download `heart.csv` manually from Kaggle
and place it at `data/raw/heart.csv`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\scripts\download_data.ps1
```

## Run

```powershell
python -m pytest -q
python -m src.train --version v1
python -m src.train --version v2
```

## API

```powershell
python -m uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`.

## MLflow

```powershell
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Dashboard: `http://127.0.0.1:5000`.

## Versioning

Initialize Git and DVC and configure the local remote:

```powershell
git init
dvc init
dvc remote add -d local_remote dvc_storage
```

Use `scripts/setup_versioning.ps1` after training both versions. Commit and push:

```powershell
git add .
git commit -m "Heart disease MLOps v1"
git tag v1
dvc push
```

Rollback and restoration:

```powershell
git checkout <v1-commit>
dvc checkout
git checkout <v2-commit>
dvc checkout
```

## Version 2 change

No genuine additional UCI records are fabricated. Version 2 therefore uses the
same cleaned dataset but changes to a top-10 mutual-information feature count
and a revised logistic-regression hyperparameter grid. This is a documented
reproducible preprocessing/modeling modification.
