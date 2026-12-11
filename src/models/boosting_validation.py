"""Reproduce the XGBoost and CatBoost comparison using train and validation only."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.data.extract import load_config
from src.data.split import _build_equivalence_groups
from src.models.pipeline import (
    build_model_pipeline,
    evaluate_with_shared_metrics,
    filter_by_window,
    predict_scores,
    prepare_xy,
)
from src.models.tree_models import TREE_GRIDS, get_tree_estimator
from src.utils.io import load_dataframe


MODELS = ("xgboost", "catboost")
WINDOWS = (1, 6, 24)
FOLDS = 3
METRICS = (
    "pr_auc",
    "roc_auc",
    "precision_at_budget",
    "recall_at_budget",
    "correct_alerts_at_budget",
    "alerts_generated",
)


def select_cohort(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    window = filter_by_window(frame, hours)
    if hours == 24:
        return window

    first_activity = pd.to_datetime(window["first_activity"], utc=True)
    run_end = pd.to_datetime(window["run_end"], utc=True)
    complete = first_activity + pd.Timedelta(hours=hours) <= run_end
    if not complete.equals(window["is_window_complete"]):
        raise ValueError(f"Observation metadata disagree for the {hours}h window.")
    return window.loc[complete]


def compare_models(
    data_dir: Path,
    seed: int,
    budget: int,
    threads: int = 4,
) -> pd.DataFrame:
    """Fit on grouped training folds and score each refitted model on validation."""
    train = load_dataframe(data_dir / "train_features.parquet")
    validation = load_dataframe(data_dir / "validation_features.parquet")
    if set(train["run_id"]).intersection(validation["run_id"]):
        raise ValueError("Training and validation simulation runs overlap.")
    group_by_run = _build_equivalence_groups(sorted(train["run_id"].unique()))

    options = {
        "xgboost": {"n_jobs": threads},
        "catboost": {"thread_count": threads, "allow_writing_files": False},
    }
    rows = []
    for hours in WINDOWS:
        train_window = select_cohort(train, hours)
        validation_window = select_cohort(validation, hours)
        X, y, columns = prepare_xy(train_window)
        groups = train_window["run_id"].map(group_by_run)

        for name in MODELS:
            estimator = get_tree_estimator(name, random_seed=seed, **options[name])
            search = GridSearchCV(
                build_model_pipeline(estimator, scale_numeric=False),
                TREE_GRIDS[name],
                cv=GroupKFold(n_splits=FOLDS),
                scoring="average_precision",
                error_score="raise",
            )
            print(f"Fitting {name} at {hours}h", flush=True)
            search.fit(X, y, groups=groups)
            scores = predict_scores(search.best_estimator_, validation_window, columns)
            if not np.isfinite(scores).all():
                raise ValueError(f"{name} produced nonfinite validation scores at {hours}h.")
            metrics = evaluate_with_shared_metrics(
                validation_window, scores, model_name=name, daily_alert_budget=budget
            )
            rows.append({
                "window_hours": hours,
                "observation_policy": "end_of_day" if hours == 24 else "strict_complete_window",
                "model_name": name,
                "selected_depth": next(iter(search.best_params_.values())),
                "train_rows": len(train_window),
                "validation_rows": len(validation_window),
                "validation_fraud_sims": int(validation_window["is_fraud"].sum()),
                "cv_pr_auc": search.best_score_,
                **{metric: metrics[metric] for metric in METRICS},
                "package_version": version(name),
            })

    return pd.DataFrame(rows).sort_values(
        ["window_hours", "pr_auc", "precision_at_budget"], ascending=[True, False, False]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/boosting_validation.csv"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.threads < 1:
        parser.error("--threads must be positive.")

    config = load_config(args.config)
    data_dir = args.processed_dir or Path(config["paths"]["processed_data"])
    summary = compare_models(
        data_dir,
        seed=int(config["random_seed"]),
        budget=int(config["evaluation"]["daily_alert_budget"]),
        threads=args.threads,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False, mode="x")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved validation metrics to {args.output}")


if __name__ == "__main__":
    main()
