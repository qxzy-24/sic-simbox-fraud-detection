from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.pipeline import (  # noqa: E402
    build_model_pipeline,
    evaluate_with_shared_metrics,
    predict_scores,
    prepare_xy,
    select_feature_columns,
    save_checkpoint,
)
from src.models.tree_models import get_tree_estimator  # noqa: E402


# -----------------------------------------------------------------------------
# Paths and frozen experiment protocol
# -----------------------------------------------------------------------------
DATA_DIR = ROOT / "data" / "processed_unseen"
TRAIN_PATH = DATA_DIR / "train_features.parquet"
VALIDATION_PATH = DATA_DIR / "validation_features.parquet"
TEST_PATH = DATA_DIR / "test_features.parquet"

KUMO_METADATA_PATH = (
    ROOT / "models" / "checkpoints" / "kumo_contexts" / "metadata.json"
)

OUTPUT_DIR = ROOT / "reports" / "boosting_final_test"
CHECKPOINT_DIR = ROOT / "models" / "checkpoints" / "boosting"

WINDOWS = (1, 6, 24)
MODEL_NAMES = ("xgboost", "catboost")
RANDOM_SEED = 44
BOOSTING_ROUNDS = 300
LEARNING_RATE = 0.05
SELECTED_DEPTH = 6
THREADS = 4
DAILY_ALERT_BUDGET = 10
BATCH_SIZE = 4096

# Same FPR caps used to select the Kumo thresholds on Validation.
ALL_FPR_CAP = 0.004
UNSEEN_FPR_CAP = 0.0105


# -----------------------------------------------------------------------------
# Data loading and integrity checks
# -----------------------------------------------------------------------------
def _read_parquet(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {split_name} data: {path}")
    frame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError(f"{split_name} data is empty: {path}")

    required = {
        "run_id",
        "sim_id",
        "window_hours",
        "is_fraud",
        "split",
        "is_window_complete",
        "seen_in_train",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{split_name} is missing required columns: {missing}")

    actual_splits = set(frame["split"].astype(str).str.lower().unique())
    if actual_splits != {split_name}:
        raise ValueError(
            f"Expected only split={split_name!r} in {path}; found {sorted(actual_splits)}"
        )

    frame = frame.copy()
    frame["run_id"] = frame["run_id"].astype(str).str.strip()
    frame["sim_id"] = frame["sim_id"].astype(str).str.strip()
    frame["window_hours"] = pd.to_numeric(
        frame["window_hours"], errors="raise"
    ).astype(int)
    frame["is_fraud"] = pd.to_numeric(
        frame["is_fraud"], errors="raise"
    ).astype(int)

    if not frame["is_fraud"].isin([0, 1]).all():
        raise ValueError(f"{split_name} has labels outside 0/1.")
    if frame["seen_in_train"].isna().any():
        raise ValueError(f"{split_name}.seen_in_train contains missing values.")
    if not frame["seen_in_train"].isin([True, False, 0, 1]).all():
        raise ValueError(f"{split_name}.seen_in_train must be boolean.")
    frame["seen_in_train"] = frame["seen_in_train"].astype(bool)

    if frame[["run_id", "sim_id"]].isna().any().any():
        raise ValueError(f"{split_name} has missing run_id or sim_id.")
    if frame[["run_id", "sim_id"]].astype(str).apply(
        lambda col: col.str.strip().eq("")
    ).any().any():
        raise ValueError(f"{split_name} has blank run_id or sim_id.")

    return frame


def _load_kumo_features() -> list[str]:
    if not KUMO_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Kumo metadata is required to enforce feature parity: "
            f"{KUMO_METADATA_PATH}"
        )
    with KUMO_METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    features = metadata.get("feature_columns")
    if not isinstance(features, list) or not features:
        raise ValueError("Kumo metadata does not contain feature_columns.")
    return [str(column) for column in features]


def _select_cohort(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Match Mustafa's strict complete-window policy for 1h/6h and end-of-day 24h."""
    window = frame.loc[frame["window_hours"] == hours].copy()
    if window.empty:
        raise ValueError(f"No {hours}h rows found in split {frame['split'].iloc[0]!r}.")

    if hours == 24:
        # The documented end-of-day cohort intentionally includes partial 24h rows.
        return window

    if not {"first_activity", "run_end"}.issubset(window.columns):
        raise ValueError(
            f"The {hours}h cohort needs first_activity and run_end to reproduce "
            "the project's strict-window eligibility check."
        )

    first_activity = pd.to_datetime(window["first_activity"], utc=True, errors="coerce")
    run_end = pd.to_datetime(window["run_end"], utc=True, errors="coerce")
    if first_activity.isna().any() or run_end.isna().any():
        raise ValueError(f"Invalid first_activity/run_end timestamps in {hours}h data.")

    timestamp_complete = (
        first_activity + pd.Timedelta(hours=hours) <= run_end
    ).to_numpy(dtype=bool)
    flag_complete = window["is_window_complete"].astype(bool).to_numpy()

    if not np.array_equal(timestamp_complete, flag_complete):
        raise ValueError(
            f"is_window_complete disagrees with timestamps for {hours}h."
        )

    return window.loc[timestamp_complete].copy()


def _check_split_run_isolation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    train_runs = set(train["run_id"])
    validation_runs = set(validation["run_id"])
    test_runs = set(test["run_id"])

    if train_runs & validation_runs:
        raise ValueError("Training and Validation run_id values overlap.")
    if train_runs & test_runs:
        raise ValueError("Training and Test run_id values overlap.")
    if validation_runs & test_runs:
        raise ValueError("Validation and Test run_id values overlap.")

    train_sims = set(train["sim_id"])
    for name, frame in (("Validation", validation), ("Test", test)):
        unseen = frame.loc[~frame["seen_in_train"], "sim_id"]
        overlap = train_sims.intersection(set(unseen))
        if overlap:
            raise ValueError(
                f"{name} marks {len(overlap)} SIM IDs unseen but they occur in Training."
            )


def _validate_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    kumo_features: list[str],
) -> list[str]:
    current_approved = select_feature_columns(train)
    if current_approved != kumo_features:
        raise ValueError(
            "Feature parity check failed. Current approved feature order differs "
            "from Kumo metadata.\n"
            f"Current pipeline: {current_approved}\n"
            f"Kumo metadata: {kumo_features}"
        )

    for split_name, frame in (
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
    ):
        missing = [column for column in kumo_features if column not in frame.columns]
        if missing:
            raise ValueError(f"{split_name} is missing model features: {missing}")

    forbidden = {"is_fraud", "seen_in_train", "split", "run_id", "sim_id"}
    leaked = forbidden.intersection(kumo_features)
    if leaked:
        raise ValueError(f"Metadata includes non-feature/leakage columns: {sorted(leaked)}")

    return kumo_features


# -----------------------------------------------------------------------------
# Validation-only threshold selection
# -----------------------------------------------------------------------------
def _rates_at_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=int)
    predicted = np.asarray(scores, dtype=float) >= threshold

    negatives = labels == 0
    positives = labels == 1

    fp = int(np.sum(predicted & negatives))
    tn = int(np.sum((~predicted) & negatives))
    tp = int(np.sum(predicted & positives))
    fn = int(np.sum((~predicted) & positives))

    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return float(fpr), float(recall)


def choose_threshold_from_validation(
    validation: pd.DataFrame,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Choose the lowest threshold meeting both All and Unseen Validation FPR caps."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(validation):
        raise ValueError("Validation score count does not match rows.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Validation scores must be finite probabilities in [0,1].")

    labels_all = validation["is_fraud"].to_numpy(dtype=int)
    unseen_mask = ~validation["seen_in_train"].to_numpy(dtype=bool)
    if not unseen_mask.any():
        raise ValueError("Validation contains no Unseen SIMs.")
    labels_unseen = labels_all[unseen_mask]
    scores_unseen = scores[unseen_mask]
    if np.unique(labels_all).size != 2 or np.unique(labels_unseen).size != 2:
        raise ValueError("Validation All and Unseen must each contain both classes.")

    candidates = np.unique(np.concatenate([scores, np.array([1.0])]))
    candidates.sort()

    chosen = None
    chosen_all_fpr = chosen_unseen_fpr = None
    chosen_all_recall = chosen_unseen_recall = None

    for threshold in candidates:
        all_fpr, all_recall = _rates_at_threshold(labels_all, scores, float(threshold))
        unseen_fpr, unseen_recall = _rates_at_threshold(
            labels_unseen, scores_unseen, float(threshold)
        )
        if all_fpr <= ALL_FPR_CAP and unseen_fpr <= UNSEEN_FPR_CAP:
            chosen = float(threshold)
            chosen_all_fpr, chosen_unseen_fpr = all_fpr, unseen_fpr
            chosen_all_recall, chosen_unseen_recall = all_recall, unseen_recall
            break

    feasible = chosen is not None
    if not feasible:
        # Preserve the model's scores; use the strictest valid threshold and flag
        # that the requested Validation operating point was unattainable.
        chosen = 1.0
        chosen_all_fpr, chosen_all_recall = _rates_at_threshold(
            labels_all, scores, chosen
        )
        chosen_unseen_fpr, chosen_unseen_recall = _rates_at_threshold(
            labels_unseen, scores_unseen, chosen
        )

    return {
        "threshold": chosen,
        "threshold_feasible_on_validation": feasible,
        "validation_all_fpr": chosen_all_fpr,
        "validation_unseen_fpr": chosen_unseen_fpr,
        "validation_all_recall": chosen_all_recall,
        "validation_unseen_recall": chosen_unseen_recall,
        "all_fpr_cap": ALL_FPR_CAP,
        "unseen_fpr_cap": UNSEEN_FPR_CAP,
    }


# -----------------------------------------------------------------------------
# Evaluation helpers and incremental report writing
# -----------------------------------------------------------------------------
def _evaluate_cohort(
    frame: pd.DataFrame,
    scores: np.ndarray,
    model_name: str,
    hours: int,
    threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    result = evaluate_with_shared_metrics(
        frame,
        scores,
        model_name=model_name,
        daily_alert_budget=DAILY_ALERT_BUDGET,
        threshold=threshold,
        default_window_hours=hours,
    )
    summary = {key: value for key, value in result.items() if key != "daily_details"}
    daily = result["daily_details"].copy()
    daily["cohort"] = "all" if len(frame) else "unknown"
    daily["threshold"] = threshold
    return summary, daily


def _prediction_frame(
    frame: pd.DataFrame,
    scores: np.ndarray,
    model_name: str,
    threshold: float,
) -> pd.DataFrame:
    result = frame[
        ["run_id", "sim_id", "window_hours", "is_fraud", "seen_in_train"]
    ].copy()
    if "observation_day" in frame.columns:
        result["observation_day"] = frame["observation_day"].to_numpy()
    else:
        result["observation_day"] = 1

    result["model_name"] = model_name
    result["y_score"] = np.asarray(scores, dtype=float)
    result["threshold"] = float(threshold)
    result["y_pred"] = (result["y_score"].to_numpy() >= threshold).astype(int)
    return result


def _save_progress(
    validation_predictions: list[pd.DataFrame],
    test_predictions: list[pd.DataFrame],
    validation_summaries: list[dict[str, Any]],
    test_summaries: list[dict[str, Any]],
    validation_daily: list[pd.DataFrame],
    test_daily: list[pd.DataFrame],
    thresholds: list[dict[str, Any]],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if validation_predictions:
        pd.concat(validation_predictions, ignore_index=True).to_csv(
            OUTPUT_DIR / "boosting_validation_predictions.csv", index=False
        )
    if test_predictions:
        pd.concat(test_predictions, ignore_index=True).to_csv(
            OUTPUT_DIR / "boosting_test_predictions.csv", index=False
        )
    if validation_summaries:
        pd.DataFrame(validation_summaries).to_csv(
            OUTPUT_DIR / "boosting_validation_summary.csv", index=False
        )
    if test_summaries:
        pd.DataFrame(test_summaries).to_csv(
            OUTPUT_DIR / "boosting_test_summary.csv", index=False
        )
    if validation_daily:
        pd.concat(validation_daily, ignore_index=True).to_csv(
            OUTPUT_DIR / "boosting_validation_daily_details.csv", index=False
        )
    if test_daily:
        pd.concat(test_daily, ignore_index=True).to_csv(
            OUTPUT_DIR / "boosting_test_daily_details.csv", index=False
        )
    if thresholds:
        pd.DataFrame(thresholds).to_csv(
            OUTPUT_DIR / "boosting_selected_thresholds.csv", index=False
        )
        with (OUTPUT_DIR / "boosting_selected_thresholds.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(thresholds, handle, indent=2)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    started = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("XGBOOST AND CATBOOST FINAL TEST EVALUATION")
    print("=" * 72)
    print("This script fits on Training, selects thresholds on Validation,")
    print("and evaluates the frozen models/thresholds on Test only once.")
    print("Depth=6, rounds=300, learning_rate=0.05, seed=44, threads=4")
    print(f"FPR caps: All={ALL_FPR_CAP:.4%}, Unseen={UNSEEN_FPR_CAP:.4%}")

    train = _read_parquet(TRAIN_PATH, "train")
    validation = _read_parquet(VALIDATION_PATH, "validation")
    test = _read_parquet(TEST_PATH, "test")
    _check_split_run_isolation(train, validation, test)

    features = _validate_features(
        train,
        validation,
        test,
        _load_kumo_features(),
    )

    print(f"\nTraining rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Features ({len(features)}): {features}")
    print("Daily alert budget:", DAILY_ALERT_BUDGET)

    validation_predictions: list[pd.DataFrame] = []
    test_predictions: list[pd.DataFrame] = []
    validation_summaries: list[dict[str, Any]] = []
    test_summaries: list[dict[str, Any]] = []
    validation_daily: list[pd.DataFrame] = []
    test_daily: list[pd.DataFrame] = []
    thresholds: list[dict[str, Any]] = []

    total_jobs = len(WINDOWS) * len(MODEL_NAMES)
    completed_jobs = 0

    for hours in WINDOWS:
        print("\n" + "=" * 72)
        print(f"WINDOW: {hours}h")
        print("=" * 72)

        train_window = _select_cohort(train, hours)
        validation_window = _select_cohort(validation, hours)
        test_window = _select_cohort(test, hours)

        if train_window["is_fraud"].nunique() != 2:
            raise ValueError(f"Training {hours}h does not contain both classes.")
        if validation_window["is_fraud"].nunique() != 2:
            raise ValueError(f"Validation {hours}h does not contain both classes.")
        if test_window["is_fraud"].nunique() != 2:
            raise ValueError(f"Test {hours}h does not contain both classes.")

        for model_name in MODEL_NAMES:
            completed_jobs += 1
            job_started = time.perf_counter()

            print(f"\n[{completed_jobs}/{total_jobs}] {model_name.upper()} – {hours}h")
            print("Training rows:", f"{len(train_window):,}")
            print("Validation rows:", f"{len(validation_window):,}")
            print("Test rows:", f"{len(test_window):,}")

            # Reuse Mustafa's estimator builders and parameters.
            if model_name == "xgboost":
                estimator = get_tree_estimator(
                    "xgboost",
                    random_seed=RANDOM_SEED,
                    n_estimators=BOOSTING_ROUNDS,
                    max_depth=SELECTED_DEPTH,
                    learning_rate=LEARNING_RATE,
                    scale_pos_weight=1.0,
                    n_jobs=THREADS,
                )
            else:
                estimator = get_tree_estimator(
                    "catboost",
                    random_seed=RANDOM_SEED,
                    iterations=BOOSTING_ROUNDS,
                    depth=SELECTED_DEPTH,
                    learning_rate=LEARNING_RATE,
                    auto_class_weights="Balanced",
                    thread_count=THREADS,
                    allow_writing_files=False,
                )

            # Exact project preprocessing: median imputation; no scaling for trees.
            pipeline = build_model_pipeline(estimator, scale_numeric=False)
            X_train, y_train, selected_columns = prepare_xy(
                train_window,
                feature_cols=features,
            )
            if selected_columns != features:
                raise ValueError("Training feature order changed unexpectedly.")

            print("Fitting model...")
            pipeline.fit(X_train, y_train)

            print("Scoring Validation...")
            validation_scores = predict_scores(
                pipeline,
                validation_window,
                feature_cols=features,
            )
            validation_scores = np.asarray(validation_scores, dtype=float).reshape(-1)

            threshold_info = choose_threshold_from_validation(
                validation_window,
                validation_scores,
            )
            threshold = float(threshold_info["threshold"])

            print(
                "Validation-selected threshold:",
                f"{threshold:.8f}",
                "| feasible:",
                threshold_info["threshold_feasible_on_validation"],
            )
            print(
                "Validation FPR All/Unseen:",
                f"{threshold_info['validation_all_fpr']:.4%}",
                "/",
                f"{threshold_info['validation_unseen_fpr']:.4%}",
            )

            # Validation summaries at the threshold selected exclusively on Validation.
            for cohort_name, cohort_mask in (
                ("all", np.ones(len(validation_window), dtype=bool)),
                ("unseen", ~validation_window["seen_in_train"].to_numpy(dtype=bool)),
            ):
                cohort_df = validation_window.loc[cohort_mask].copy()
                cohort_scores = validation_scores[cohort_mask]
                if cohort_df["is_fraud"].nunique() != 2:
                    raise ValueError(
                        f"Validation {cohort_name} {hours}h lacks both classes."
                    )
                summary, daily = _evaluate_cohort(
                    cohort_df,
                    cohort_scores,
                    model_name,
                    hours,
                    threshold,
                )
                summary.update({
                    "cohort": cohort_name,
                    "threshold": threshold,
                    "threshold_feasible_on_validation": threshold_info[
                        "threshold_feasible_on_validation"
                    ],
                })
                validation_summaries.append(summary)
                daily["cohort"] = cohort_name
                daily["model_name"] = model_name
                daily["window_hours"] = hours
                validation_daily.append(daily)

            validation_predictions.append(
                _prediction_frame(
                    validation_window,
                    validation_scores,
                    model_name,
                    threshold,
                )
            )

            # Final Test scoring. No Test labels/scores are used in threshold selection.
            print("Scoring Test with frozen threshold...")
            test_scores = predict_scores(
                pipeline,
                test_window,
                feature_cols=features,
            )
            test_scores = np.asarray(test_scores, dtype=float).reshape(-1)

            if len(test_scores) != len(test_window):
                raise ValueError("Test prediction count does not match Test rows.")
            if not np.isfinite(test_scores).all():
                raise ValueError(f"{model_name} produced non-finite Test scores.")
            if np.any((test_scores < 0) | (test_scores > 1)):
                raise ValueError(f"{model_name} Test scores are outside [0,1].")

            for cohort_name, cohort_mask in (
                ("all", np.ones(len(test_window), dtype=bool)),
                ("unseen", ~test_window["seen_in_train"].to_numpy(dtype=bool)),
            ):
                cohort_df = test_window.loc[cohort_mask].copy()
                cohort_scores = test_scores[cohort_mask]
                if cohort_df.empty or cohort_df["is_fraud"].nunique() != 2:
                    raise ValueError(
                        f"Test {cohort_name} {hours}h must contain both classes."
                    )
                summary, daily = _evaluate_cohort(
                    cohort_df,
                    cohort_scores,
                    model_name,
                    hours,
                    threshold,
                )
                summary.update({
                    "cohort": cohort_name,
                    "threshold": threshold,
                    "threshold_feasible_on_validation": threshold_info[
                        "threshold_feasible_on_validation"
                    ],
                })
                test_summaries.append(summary)
                daily["cohort"] = cohort_name
                daily["model_name"] = model_name
                daily["window_hours"] = hours
                test_daily.append(daily)

            test_predictions.append(
                _prediction_frame(
                    test_window,
                    test_scores,
                    model_name,
                    threshold,
                )
            )

            threshold_record = {
                "model_name": model_name,
                "window_hours": hours,
                **threshold_info,
                "selected_depth": SELECTED_DEPTH,
                "boosting_rounds": BOOSTING_ROUNDS,
                "learning_rate": LEARNING_RATE,
                "random_seed": RANDOM_SEED,
                "feature_count": len(features),
                "feature_columns": features,
            }
            thresholds.append(threshold_record)

            # Save the fitted pipeline for reproducibility and later error review.
            checkpoint_path = CHECKPOINT_DIR / f"{model_name}_{hours}h.joblib"
            save_checkpoint(
                pipeline,
                features,
                path=checkpoint_path,
                metadata={
                    "model_name": model_name,
                    "window_hours": hours,
                    "selected_depth": SELECTED_DEPTH,
                    "boosting_rounds": BOOSTING_ROUNDS,
                    "learning_rate": LEARNING_RATE,
                    "random_seed": RANDOM_SEED,
                    "threshold": threshold,
                    "threshold_feasible_on_validation": threshold_info[
                        "threshold_feasible_on_validation"
                    ],
                    "feature_count": len(features),
                },
            )

            _save_progress(
                validation_predictions,
                test_predictions,
                validation_summaries,
                test_summaries,
                validation_daily,
                test_daily,
                thresholds,
            )

            print("Test All PR-AUC:", f"{test_summaries[-2]['pr_auc']:.6f}")
            print("Test Unseen PR-AUC:", f"{test_summaries[-1]['pr_auc']:.6f}")
            print("Checkpoint:", checkpoint_path)
            print("Job runtime:", f"{time.perf_counter() - job_started:.1f}s")

            del pipeline, estimator, X_train, y_train

    _save_progress(
        validation_predictions,
        test_predictions,
        validation_summaries,
        test_summaries,
        validation_daily,
        test_daily,
        thresholds,
    )

    print("\n" + "=" * 72)
    print("BOOSTING FINAL TEST COMPLETED")
    print("=" * 72)
    print("Successful models:", total_jobs)
    print("Elapsed seconds:", round(time.perf_counter() - started, 2))
    print("Reports:", OUTPUT_DIR)
    print("Checkpoints:", CHECKPOINT_DIR)
    print("Test summary:", OUTPUT_DIR / "boosting_test_summary.csv")
    print("Test predictions:", OUTPUT_DIR / "boosting_test_predictions.csv")


if __name__ == "__main__":
    main()
