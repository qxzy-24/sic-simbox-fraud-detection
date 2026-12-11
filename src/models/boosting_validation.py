"""Compare boosted models and cumulative early detection on validation only."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.data.extract import load_config
from src.data.split import _build_equivalence_groups
from src.evaluation.early_detection import evaluate_early_detection
from src.models.pipeline import (
    build_model_pipeline,
    evaluate_with_shared_metrics,
    filter_by_window,
    predict_scores,
    prepare_xy,
)
from src.models.tree_models import TREE_GRIDS, get_tree_estimator
from src.utils.io import load_dataframe


WINDOWS = (1, 6, 24)
STRICT_WINDOWS = (1, 6)
FOLDS = 3
MODEL_DEPTH = {"xgboost": "model__max_depth", "catboost": "model__depth"}
METRICS = (
    "pr_auc", "roc_auc", "precision_at_budget", "recall_at_budget",
    "correct_alerts_at_budget", "alerts_generated",
)


def complete_windows(frame: pd.DataFrame) -> pd.Series:
    first_activity = pd.to_datetime(frame["first_activity"], utc=True)
    run_end = pd.to_datetime(frame["run_end"], utc=True)
    complete = first_activity + pd.to_timedelta(frame["window_hours"], unit="h") <= run_end
    if first_activity.isna().any() or run_end.isna().any() or not complete.equals(frame["is_window_complete"]):
        raise ValueError("Observation metadata disagree with the complete-window flags.")
    return complete


def unseen_training_folds(frame: pd.DataFrame, groups: pd.Series, labels: np.ndarray):
    """Keep run variants together and score only fold-unseen SIM numbers."""
    folds = []
    for fit, holdout in GroupKFold(n_splits=FOLDS).split(frame, labels, groups):
        seen = set(frame["sim_id"].iloc[fit])
        eligible = ~frame["sim_id"].iloc[holdout].isin(seen)
        unseen = holdout[eligible.to_numpy()]
        if np.unique(labels[unseen]).size != 2:
            raise ValueError("Each unseen tuning cohort must contain both classes.")
        folds.append((fit, unseen))
    return folds


def compare_on_validation(
    data_dir: Path,
    seed: int,
    budget: int,
    threshold: float,
    threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = load_dataframe(data_dir / "train_features.parquet")
    validation = load_dataframe(data_dir / "validation_features.parquet")
    if set(train["run_id"]).intersection(validation["run_id"]):
        raise ValueError("Training and validation simulation runs overlap.")
    if not validation["seen_in_train"].equals(validation["sim_id"].isin(set(train["sim_id"]))):
        raise ValueError("Unseen SIM flags do not match the training population.")
    variants = _build_equivalence_groups(sorted(train["run_id"].unique()))

    options = {
        "xgboost": {"n_jobs": threads},
        "catboost": {"thread_count": threads, "allow_writing_files": False},
    }
    ranking_rows = []
    detection_frames = []
    for name, estimator_options in options.items():
        window_predictions = []
        for hours in WINDOWS:
            fitting = filter_by_window(train, hours)
            window = filter_by_window(validation, hours).reset_index(drop=True)
            if hours in STRICT_WINDOWS:
                fitting = fitting.loc[complete_windows(fitting)]
                eligible = complete_windows(window)
            else:
                eligible = pd.Series(True, index=window.index)
            X, y, columns = prepare_xy(fitting)
            if "data_volume" not in columns or len(columns) != 16:
                raise ValueError("Use the grouped feature exports with all 16 inputs, including data_volume.")

            groups = fitting["run_id"].map(variants)
            search = GridSearchCV(
                build_model_pipeline(
                    get_tree_estimator(name, random_seed=seed, **estimator_options), scale_numeric=False
                ),
                TREE_GRIDS[name],
                cv=unseen_training_folds(fitting, groups, y),
                scoring="average_precision",
                error_score="raise",
            )
            print(f"Fitting {name} at {hours}h", flush=True)
            search.fit(X, y)

            scores = pd.Series(np.nan, index=window.index)
            scores.loc[eligible] = predict_scores(search.best_estimator_, window.loc[eligible], columns)
            unseen = ~window["seen_in_train"]
            for cohort, selected in (("unseen_sims", eligible & unseen), ("all_sims", eligible)):
                population = window.loc[selected]
                metrics = evaluate_with_shared_metrics(
                    population, scores.loc[selected].to_numpy(), model_name=name, daily_alert_budget=budget
                )
                fraud = int(population["is_fraud"].sum())
                ranking_rows.append({
                    "window_hours": hours,
                    "observation_policy": "end_of_day" if hours == 24 else "strict_complete_window",
                    "validation_cohort": cohort,
                    "model_name": name,
                    "selected_depth": search.best_params_[MODEL_DEPTH[name]],
                    "train_rows": len(fitting),
                    "validation_rows": len(population),
                    "validation_fraud_sims": fraud,
                    "validation_fraud_share": fraud / len(population),
                    "cv_unseen_pr_auc": search.best_score_,
                    **{metric: metrics[metric] for metric in METRICS},
                    "package_version": version(name),
                })

            if hours in STRICT_WINDOWS:
                window_predictions.append(window[[
                    "run_id", "sim_id", "window_hours", "first_activity", "run_end",
                    "observed_hours", "is_window_complete", "seen_in_train", "is_fraud",
                ]].assign(model_name=name, y_score=scores))

        predictions = pd.concat(window_predictions, ignore_index=True)
        for cohort, frame in (("unseen_sims", predictions.loc[~predictions["seen_in_train"]]),
                              ("all_sims", predictions)):
            _, summary = evaluate_early_detection(frame, threshold=threshold, windows_hours=STRICT_WINDOWS)
            detection_frames.append(summary.assign(validation_cohort=cohort))

    ranking = pd.DataFrame(ranking_rows).sort_values(
        ["window_hours", "validation_cohort", "pr_auc"], ascending=[True, False, False]
    )
    detection = pd.concat(detection_frames, ignore_index=True)
    return ranking, detection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/boosting_validation"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    if args.threads < 1 or not 0 <= args.threshold <= 1:
        parser.error("Threads must be positive and the threshold must be between 0 and 1.")

    config = load_config(args.config)
    ranking, detection = compare_on_validation(
        args.processed_dir,
        seed=int(config["random_seed"]),
        budget=int(config["evaluation"]["daily_alert_budget"]),
        threshold=args.threshold,
        threads=args.threads,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ranking.to_csv(args.output_dir / "validation_ranking.csv", index=False)
    detection.to_csv(args.output_dir / "cumulative_detection.csv", index=False)
    print(f"Saved both aggregate validation tables to {args.output_dir}")


if __name__ == "__main__":
    main()
