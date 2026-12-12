
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.early_detection import evaluate_early_detection
from src.evaluation.metrics import (
    DEFAULT_ALERT_BUDGET,
    DEFAULT_THRESHOLD,
    evaluate_predictions,
)
from src.models.kumo_context import build_class_balanced_context
from src.models.kumo_tabular import KumoTabularClassifier
from src.models.pipeline import (
    build_prediction_frame,
    select_feature_columns,
)


MODEL_NAME = "Kumo-Tabular"

STRICT_WINDOWS = (1, 6)
ALL_WINDOWS = (1, 6, 24)

REQUIRED_COLUMNS = {
    "run_id",
    "sim_id",
    "window_hours",
    "is_fraud",
    "split",
    "seen_in_train",
    "first_activity",
    "run_end",
    "observed_hours",
    "is_window_complete",
}


def load_split(data_dir: Path, split_name: str) -> pd.DataFrame:
    """Load and validate one processed dataset split."""

    path = data_dir / f"{split_name}_features.parquet"

    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}"
        )

    df = pd.read_parquet(path)

    if df.empty:
        raise ValueError(f"{split_name} dataset is empty.")

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"{split_name} dataset is missing columns: {sorted(missing)}"
        )

    actual_splits = (
        df["split"].astype("string").str.strip().str.lower().unique()
    )

    if set(actual_splits) != {split_name}:
        raise ValueError(
            f"Expected only '{split_name}' rows, "
            f"but found {actual_splits.tolist()}."
        )

    if df["seen_in_train"].isna().any():
        raise ValueError(
            f"{split_name} has missing seen_in_train values."
        )

    if not df["is_fraud"].isin([0, 1]).all():
        raise ValueError(
            f"{split_name} contains invalid fraud labels."
        )

    duplicate_count = df.duplicated(
        ["run_id", "sim_id", "window_hours"]
    ).sum()

    if duplicate_count:
        raise ValueError(
            f"{split_name} contains {duplicate_count} "
            "duplicate run/SIM/window observations."
        )

    return df


def validate_feature_columns(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> list[str]:
    """Use the project's shared feature-selection rules."""

    feature_columns = select_feature_columns(train_df)

    if not feature_columns:
        raise ValueError("No model features were selected.")

    if "seen_in_train" in feature_columns:
        raise ValueError(
            "seen_in_train must never be used as a model feature."
        )

    missing_validation = [
        col for col in feature_columns
        if col not in validation_df.columns
    ]

    if missing_validation:
        raise ValueError(
            "Validation is missing model features: "
            f"{missing_validation}"
        )

    print("\nApproved model features:")
    print("Feature count:", len(feature_columns))
    print(feature_columns)

    return feature_columns


def score_validation_window(
    model: KumoTabularClassifier,
    validation_df: pd.DataFrame,
    window_hours: int,
    batch_size: int,
) -> pd.DataFrame:
    """Score one validation window.

    For 1h and 6h, incomplete observations retain NaN scores.
    For 24h, all end-of-run observations are scored.
    """

    window_df = validation_df.loc[
        validation_df["window_hours"] == window_hours
    ].copy()

    if window_df.empty:
        raise ValueError(
            f"No validation rows for {window_hours}h."
        )

    strict = window_hours in STRICT_WINDOWS

    window_df["y_score"] = np.nan

    if strict:
        complete_mask = window_df[
            "is_window_complete"
        ].astype(bool)

        query_df = window_df.loc[complete_mask].copy()

        if query_df.empty:
            raise ValueError(
                f"No complete validation observations for {window_hours}h."
            )

        scores = model.predict_scores(
            query_df,
            batch_size=batch_size,
        )

        window_df.loc[query_df.index, "y_score"] = scores

        print(
            f"{window_hours}h validation: "
            f"{len(query_df)} complete rows scored; "
            f"{int((~complete_mask).sum())} incomplete rows left unscored."
        )

    else:
        # Nominal 24h means end-of-run:
        # use all records available until the run ends.
        scores = model.predict_scores(
            window_df,
            batch_size=batch_size,
        )

        window_df["y_score"] = scores

        print(
            f"24h end-of-run validation: "
            f"{len(window_df)} rows scored."
        )

    eligible_scores = window_df.loc[
        window_df["y_score"].notna(),
        "y_score",
    ].to_numpy(dtype=float)

    if not np.isfinite(eligible_scores).all():
        raise ValueError(
            f"Invalid prediction scores at window {window_hours}h."
        )

    if (
        (eligible_scores < 0).any()
        or (eligible_scores > 1).any()
    ):
        raise ValueError(
            f"Prediction scores outside [0, 1] at {window_hours}h."
        )

    return window_df


def select_cohort(
    predictions: pd.DataFrame,
    cohort: str,
) -> pd.DataFrame:
    """Select all SIMs or SIMs unseen during training."""

    if cohort == "all":
        return predictions.copy()

    if cohort == "unseen":
        return predictions.loc[
            ~predictions["seen_in_train"].astype(bool)
        ].copy()

    raise ValueError(f"Unknown cohort: {cohort}")


def build_early_prediction_table(
    scored_windows: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    """Combine 1h and 6h scores for cumulative early detection."""

    columns = [
        "run_id",
        "sim_id",
        "first_activity",
        "run_end",
        "window_hours",
        "is_fraud",
        "y_score",
        "observed_hours",
        "is_window_complete",
        "split",
        "seen_in_train",
    ]

    parts = []

    for window_hours in STRICT_WINDOWS:
        part = scored_windows[window_hours].loc[
            :,
            columns,
        ].copy()

        part.insert(0, "model_name", MODEL_NAME)
        parts.append(part)

    result = pd.concat(parts, ignore_index=True)

    return result


def evaluate_early_cohort(
    predictions: pd.DataFrame,
    cohort: str,
    threshold: float,
) -> pd.DataFrame:
    """Evaluate cumulative 1h/6h detection for one SIM cohort."""

    cohort_df = select_cohort(predictions, cohort)

    if cohort_df.empty:
        raise ValueError(
            f"No validation observations for cohort '{cohort}'."
        )

    _, summary = evaluate_early_detection(
        cohort_df,
        threshold=threshold,
        windows_hours=STRICT_WINDOWS,
    )

    summary["cohort"] = cohort

    return summary


def evaluate_end_of_run_cohort(
    predictions: pd.DataFrame,
    cohort: str,
    threshold: float,
    daily_alert_budget: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the nominal 24h end-of-run predictions."""

    cohort_df = select_cohort(predictions, cohort)

    if cohort_df.empty:
        raise ValueError(
            f"No 24h validation observations for cohort '{cohort}'."
        )

    prediction_frame = build_prediction_frame(
        cohort_df,
        y_score=cohort_df["y_score"].to_numpy(dtype=float),
        model_name=MODEL_NAME,
        default_window_hours=24,
    )

    # One end-of-run checkpoint per simulation run.
    prediction_frame["observation_day"] = "end_of_run"

    summary, daily_details = evaluate_predictions(
        prediction_frame,
        threshold=threshold,
        daily_alert_budget=daily_alert_budget,
    )

    summary["cohort"] = cohort
    daily_details["cohort"] = cohort

    return summary, daily_details


def run_experiments(args: argparse.Namespace) -> None:
    """Run the three Kumo experiments on train and validation only."""

    data_dir = args.processed_dir
    output_dir = args.output_dir

    print("=" * 65)
    print("KUMO FRAUDZEN EXPERIMENT")
    print("=" * 65)

    print("Processed data:", data_dir)
    print("Device:", args.device)
    print("Context size:", args.context_size)
    print("Positive share:", args.positive_share)
    print("Threshold:", args.threshold)

    # Deliberately do not load test data during validation experiments.
    train_df = load_split(data_dir, "train")
    validation_df = load_split(data_dir, "validation")

    if not train_df["seen_in_train"].astype(bool).all():
        raise ValueError(
            "Training contains rows not marked as seen_in_train."
        )

    feature_columns = validate_feature_columns(
        train_df,
        validation_df,
    )

    contexts = []
    scored_windows = {}

    for window_hours in ALL_WINDOWS:

        print("\n" + "=" * 65)
        print(f"KUMO EXPERIMENT: {window_hours}h")
        print("=" * 65)

        # Select a reproducible class-balanced context from Training.
        context_df = build_class_balanced_context(
            train_df,
            context_size=args.context_size,
            positive_share=args.positive_share,
            window_hours=window_hours,
            random_state=args.random_state,
        )

        model = KumoTabularClassifier(
            size=args.size,
            device=args.device,
            num_estimators=args.num_estimators,
            estimator_batch_size=args.estimator_batch_size,
            random_state=args.random_state,
        )

        try:
            model.fit_context(
                context_df,
                feature_cols=feature_columns,
            )

            context_summary = model.get_context_summary()
            contexts.append(context_summary)

            print("\nContext summary:")
            print(context_summary)

            scored = score_validation_window(
                model=model,
                validation_df=validation_df,
                window_hours=window_hours,
                batch_size=args.batch_size,
            )

            scored_windows[window_hours] = scored

        finally:
            if model.is_fitted_:
                model.clear()

    # ---------------------------------------------------------
    # Strict cumulative early detection: 1h and 6h
    # ---------------------------------------------------------

    early_predictions = build_early_prediction_table(
        scored_windows
    )

    early_summaries = []

    for cohort in ("all", "unseen"):
        print(f"\nEvaluating early detection: {cohort}")

        summary = evaluate_early_cohort(
            early_predictions,
            cohort=cohort,
            threshold=args.threshold,
        )

        early_summaries.append(summary)

    early_summary = pd.concat(
        early_summaries,
        ignore_index=True,
    )

    # ---------------------------------------------------------
    # Nominal 24h end-of-run evaluation
    # ---------------------------------------------------------

    end_of_run_predictions = scored_windows[24]

    eod_summaries = []
    eod_daily_details = []

    for cohort in ("all", "unseen"):
        print(f"\nEvaluating 24h end-of-run: {cohort}")

        summary, daily = evaluate_end_of_run_cohort(
            end_of_run_predictions,
            cohort=cohort,
            threshold=args.threshold,
            daily_alert_budget=args.daily_alert_budget,
        )

        eod_summaries.append(summary)
        eod_daily_details.append(daily)

    eod_summary = pd.concat(
        eod_summaries,
        ignore_index=True,
    )

    eod_daily = pd.concat(
        eod_daily_details,
        ignore_index=True,
    )

    # ---------------------------------------------------------
    # Save aggregate reports
    # ---------------------------------------------------------

    output_dir.mkdir(parents=True, exist_ok=True)

    early_path = output_dir / "kumo_early_detection_validation.csv"
    eod_path = output_dir / "kumo_end_of_run_validation.csv"
    daily_path = output_dir / "kumo_end_of_run_daily_details.csv"
    context_path = output_dir / "kumo_context_summaries.csv"

    early_summary.to_csv(early_path, index=False)
    eod_summary.to_csv(eod_path, index=False)
    eod_daily.to_csv(daily_path, index=False)
    pd.DataFrame(contexts).to_csv(context_path, index=False)

    print("\n" + "=" * 65)
    print("KUMO EARLY DETECTION RESULTS")
    print("=" * 65)
    print(early_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("KUMO 24H END-OF-RUN RESULTS")
    print("=" * 65)
    print(eod_summary.to_string(index=False))

    print("\nReports saved:")
    print(early_path)
    print(eod_path)
    print(daily_path)
    print(context_path)

    print("\nKUMO FRAUDZEN VALIDATION EXPERIMENT COMPLETED")
    print("The test split was not used.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Kumo-Tabular on processed FraudZen data."
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed_unseen"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/kumo_fraudzen"),
    )

    parser.add_argument(
        "--context-size",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--positive-share",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--size",
        choices=["small", "medium", "large"],
        default="small",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    parser.add_argument(
        "--num-estimators",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--estimator-batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )

    parser.add_argument(
        "--daily-alert-budget",
        type=int,
        default=DEFAULT_ALERT_BUDGET,
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=44,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 0 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    run_experiments(args)


if __name__ == "__main__":
    main()
