# Voyager SIM-box Detection

Prototype for detecting SIM-box fraud from mobile call records. The project is
organized as a pipeline: data preparation, feature construction, model
comparison, evaluation, and an analyst-facing API and dashboard.

## Project status

The FraudZen source schema has not yet been confirmed in this repository.
Before running data extraction, Lina should map the dataset's exact column names
in `configs/config.yaml`. The project deliberately fails on missing or
ambiguous schema fields instead of guessing.

## Ownership

- Lina: extraction, data cleaning, run split coordination, traffic/mobility
  features, and replay.
- Omar: call-graph features.
- Mustafa: shared model pipeline, baselines, XGBoost/CatBoost, and API schemas.
- Sameeh: Kumo-Tabular integration and final model selection.
- Hamzah: metrics, robustness, early detection, and explanations.
- Mohamad: API service, database, dashboard, and containerized demo.

## Setup

Use Python 3.11 or 3.12 for broad compatibility with the planned ML libraries.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

For the Kumo-Tabular Colab workflow, install `requirements-colab.txt` in the
Colab environment after Sameeh confirms the package and runtime requirements.

For Docker Compose, copy `.env.example` to `.env` (or export `POSTGRES_DB`,
`POSTGRES_USER`, and `POSTGRES_PASSWORD` in your shell) before starting
services. Do not commit the `.env` file.

The API requires a trained checkpoint at `models/checkpoints/final.joblib`.
Until one is available, `/health` works and `/predict` reports that the model
is not configured.

## Data safety and evaluation

- Keep original and generated datasets out of Git.
- Only commit a synthetic sample or a dataset subset approved for redistribution.
- Assign complete simulation runs to exactly one of train, validation, or test.
- Use validation data for model selection and threshold setting; reserve test
  data for final evaluation.
- Do not use another SIM's fraud label when generating features.
- Build graph features only from permitted records; never use test labels.

## Run tests

```powershell
python -m pytest
```

## Configure the source schema

Edit `source_columns` in `configs/config.yaml` to map canonical project names
(`run_id`, `sim_id`, `caller_id`, and so on) to the exact names in FraudZen.
Do not assume the names in the sample file match the source dataset.
