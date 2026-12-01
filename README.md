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
git checkout v1
.\\.venv\\Scripts\\python.exe -m dvc checkout
git checkout v2
.\\.venv\\Scripts\\python.exe -m dvc checkout
git switch master
.\\.venv\\Scripts\\python.exe -m dvc checkout
```

Verified restoration results:

- `v1` commit: `1b037fa`
- v1 cleaned dataset SHA-256: `29c8c4bafa47abfef37dd7fad536829b48e389820047c1e69900a24ca12eae7c`
- v1 model SHA-256: `2506e7599166a7b13f98341ad3f95f9346a71a51d0bd2bc4080941bb5e15eb20`
- v1 configuration: `C=0.1`, `penalty=l2`, `solver=liblinear`, `class_weight=balanced`, `max_iter=2000`
- `v2` commit: `a79f727`
- v2 cleaned dataset SHA-256: `29c8c4bafa47abfef37dd7fad536829b48e389820047c1e69900a24ca12eae7c`
- v2 model SHA-256: `4b411eee5ed788be9a582a406c058294afa9dfdd299ac36ee6a6713963df58bc`
- v2 configuration: `C=2.0`, `penalty=l2`, `solver=liblinear`, `class_weight=None`, `max_iter=2000`
- Final state restored to `master`, commit `87d55b2`, and `dvc status` reports "Data and pipelines are up to date."

## MLflow server and registry

The verified tracking server command is:

```powershell
.\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

The server responds with HTTP 200 at `http://127.0.0.1:5000`.
The superior v1 run was registered as model
`Heart_Disease_Logistic_Regression`, version `1`, with the `champion` alias.

## Version 2 change

No genuine additional UCI records are fabricated. Version 2 therefore uses the
same cleaned dataset but changes to a top-10 mutual-information feature count
and a revised logistic-regression hyperparameter grid. This is a documented
reproducible preprocessing/modeling modification.
