
"""Voyager validation-only threshold optimization.

Find the highest shared threshold that satisfies a
cumulative six-hour detection target in both the
unseen-SIM and all-SIM validation populations.

This module evaluates exported predictions.
It does not train models or select a final candidate.
"""

import argparse
import math

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.early_detection import (
    evaluate_early_detection,
)


DEFAULT_TARGETS = (0.80, 0.90, 0.95, 0.97)

KEYS = ["run_id", "sim_id", "window_hours"]

SIM_KEYS = ["run_id", "sim_id"]

METADATA = [
    "y_true",
    "seen_in_train",
    "is_window_complete",
    "first_activity_time",
    "run_end_time",
    "observed_hours",
]

ALIASES = {
    "is_fraud": "y_true",
    "first_activity": "first_activity_time",
    "run_end": "run_end_time",
}


def normalize_columns(frame):

    frame = frame.copy()

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names.")

    for original, canonical in ALIASES.items():

        if original in frame.columns:

            if canonical in frame.columns:
                raise ValueError(
                    f"Ambiguous columns: {original}, {canonical}"
                )

            frame = frame.rename(
                columns={original: canonical}
            )

    return frame


def require_columns(frame, columns):

    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )


def require_validation_split(frame):

    if "split" in frame.columns:

        if not frame["split"].eq(
            "validation"
        ).fillna(False).all():

            raise ValueError(
                "Threshold optimization requires validation data."
            )


def normalize_keys(frame):

    if frame[KEYS].isna().any().any():
        raise ValueError("Missing SIM-window identifiers.")

    for col in SIM_KEYS:

        frame[col] = frame[col].astype(str)

        if frame[col].str.strip().eq("").any():
            raise ValueError("Empty SIM-window identifier.")

    hours = pd.to_numeric(
        frame["window_hours"],
        errors="raise",
    )

    if not hours.isin([1, 6]).all():
        raise ValueError(
            "Only strict 1h and 6h windows are supported."
        )

    frame["window_hours"] = hours.astype(int)

    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate SIM-window predictions.")

    return frame.sort_values(
        KEYS
    ).reset_index(drop=True)


def validate_boolean_columns(frame):

    for col in [
        "seen_in_train",
        "is_window_complete",
    ]:

        if (
            not pd.api.types.is_bool_dtype(frame[col])
            or frame[col].isna().any()
        ):
            raise ValueError(
                f"{col} must contain nonmissing Boolean values."
            )


def verify_validation_predictions(
    predictions,
    validation,
):
    """Verify a validation export for threshold optimization."""

    return verify_partition_predictions(
        predictions,
        validation,
        expected_split="validation",
    )


def verify_partition_predictions(
    predictions,
    validation,
    *,
    expected_split,
):
    """Match predictions against the expected reference partition.

    The reference frame may be validation or test.
    Threshold optimization always uses the validation wrapper.
    """

    if expected_split not in ("validation", "test"):
        raise ValueError("Unsupported evaluation split.")

    predictions = normalize_columns(predictions)
    validation = normalize_columns(validation)

    require_columns(
        predictions,
        KEYS + METADATA + ["model_name", "y_score"],
    )

    require_columns(
        validation,
        KEYS + METADATA,
    )

    if expected_split == "validation":

        require_validation_split(predictions)
        require_validation_split(validation)

    else:

        for frame in (predictions, validation):

            if (
                "split" not in frame.columns
                or not frame["split"].eq(
                    expected_split
                ).fillna(False).all()
            ):
                raise ValueError(
                    "Final evaluation requires explicit test metadata."
                )

    validation = validation.loc[
        validation["window_hours"].isin([1, 6])
    ].copy()

    if predictions.empty or validation.empty:
        raise ValueError("Validation data cannot be empty.")

    predictions = normalize_keys(predictions)
    validation = normalize_keys(validation)

    if not np.array_equal(
        predictions[KEYS].to_numpy(),
        validation[KEYS].to_numpy(),
    ):
        raise ValueError(
            "Prediction keys do not match local validation."
        )

    # Each represented SIM must have both checkpoints,
    # even if one or both observations are incomplete.

    counts = predictions.groupby(
        SIM_KEYS
    )["window_hours"].nunique()

    if not counts.eq(2).all():
        raise ValueError(
            "Every SIM requires both 1h and 6h rows."
        )

    validate_boolean_columns(predictions)
    validate_boolean_columns(validation)

    for col in [
        "y_true",
        "seen_in_train",
        "is_window_complete",
    ]:

        if not np.array_equal(
            predictions[col].to_numpy(),
            validation[col].to_numpy(),
        ):
            raise ValueError(
                f"Validation metadata mismatch: {col}"
            )

    for col in [
        "first_activity_time",
        "run_end_time",
    ]:

        supplied = pd.to_datetime(
            predictions[col],
            utc=True,
            format="mixed",
            errors="raise",
        )

        expected = pd.to_datetime(
            validation[col],
            utc=True,
            format="mixed",
            errors="raise",
        )

        if supplied.isna().any() or not supplied.eq(
            expected
        ).all():

            raise ValueError(
                f"Validation metadata mismatch: {col}"
            )

        predictions[col] = supplied

    supplied_hours = pd.to_numeric(
        predictions["observed_hours"],
        errors="raise",
    )

    expected_hours = pd.to_numeric(
        validation["observed_hours"],
        errors="raise",
    )

    if not np.allclose(
        supplied_hours,
        expected_hours,
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            "Validation metadata mismatch: observed_hours"
        )

    predictions["observed_hours"] = supplied_hours

    if (
        predictions["model_name"].isna().any()
        or predictions["model_name"].nunique() != 1
        or predictions["model_name"].astype(str)
        .str.strip().eq("").any()
    ):
        raise ValueError(
            "Evaluate exactly one named candidate at a time."
        )

    complete = predictions["is_window_complete"]

    if predictions.loc[
        ~complete, "y_score"
    ].notna().any():

        raise ValueError(
            "Incomplete observations must have blank scores."
        )

    predictions["y_score"] = pd.to_numeric(
        predictions["y_score"],
        errors="raise",
    )

    scores = predictions.loc[
        complete, "y_score"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError(
            "Complete windows require valid probability scores."
        )

    membership = predictions.groupby(
        SIM_KEYS
    )["seen_in_train"].nunique()

    if not membership.eq(1).all():
        raise ValueError(
            "Inconsistent subscriber membership flags."
        )

    predictions["split"] = expected_split

    # Reuse the original evaluator to independently
    # validate timestamps, censoring and label consistency.

    evaluate_early_detection(
        predictions,
        threshold=0.5,
    )

    return predictions


def get_cumulative_scores(predictions):
    """Return cumulative scores for complete six-hour observations."""

    six = predictions.loc[
        (predictions["window_hours"] == 6)
        & predictions["is_window_complete"]
    ].copy()

    one = predictions.loc[
        predictions["window_hours"] == 1,
        SIM_KEYS + ["y_score"],
    ].rename(
        columns={"y_score": "score_1h"}
    )

    eligible = six.merge(
        one,
        on=SIM_KEYS,
        how="left",
        validate="one_to_one",
    )

    scores = eligible[
        ["score_1h", "y_score"]
    ].to_numpy(dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError(
            "Missing eligible checkpoint scores."
        )

    eligible["cumulative_score"] = np.maximum(
        eligible["score_1h"],
        eligible["y_score"],
    )

    return eligible


def highest_threshold(fraud_scores, target):
    """Return the exact inclusive score boundary."""

    scores = np.asarray(
        fraud_scores,
        dtype=float,
    )

    target = float(target)

    if not np.isfinite(target) or not 0 < target <= 1:
        raise ValueError(
            "Detection target must be greater than 0 and at most 1."
        )

    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError(
            "No eligible fraud observations."
        )

    if (
        not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Invalid fraud scores.")

    # Decimal avoids accidental rounding at exact
    # integer detection-count boundaries.

    required = math.ceil(
        Decimal(str(target)) * len(scores)
    )

    ordered = np.sort(scores)[::-1]

    return float(ordered[required - 1])


def evaluate_populations(predictions, threshold):
    """Evaluate the same fixed threshold in both populations."""

    populations = {
        "new_sims": predictions.loc[
            ~predictions["seen_in_train"]
        ],
        "all_sims": predictions,
    }

    summaries = []

    for population, frame in populations.items():

        _, summary = evaluate_early_detection(
            frame,
            threshold=threshold,
        )

        summary["population"] = population

        summary["fraud_prevalence"] = (
            summary["eligible_fraud_sims"]
            / (
                summary["eligible_fraud_sims"]
                + summary["eligible_normal_sims"]
            )
        )

        summaries.append(summary)

    return pd.concat(
        summaries,
        ignore_index=True,
    )


def analyze_thresholds(
    predictions,
    validation,
    targets=DEFAULT_TARGETS,
):
    """Calculate validation-only candidate operating points."""

    predictions = verify_validation_predictions(
        predictions,
        validation,
    )

    targets = tuple(float(t) for t in targets)

    if not targets or len(set(targets)) != len(targets):
        raise ValueError(
            "Supply nonempty, unique detection targets."
        )

    eligible = get_cumulative_scores(
        predictions
    )

    fraud = eligible.loc[
        eligible["y_true"] == 1
    ]

    new_fraud = fraud.loc[
        ~fraud["seen_in_train"],
        "cumulative_score",
    ]

    all_fraud = fraud["cumulative_score"]

    summaries = []

    for target in targets:

        new_boundary = highest_threshold(
            new_fraud,
            target,
        )

        all_boundary = highest_threshold(
            all_fraud,
            target,
        )

        # A shared threshold must satisfy both cohorts.

        threshold = min(
            new_boundary,
            all_boundary,
        )

        summary = evaluate_populations(
            predictions,
            threshold,
        )

        summary["target_detection"] = target

        six = summary.loc[
            summary["window_hours"] == 6
        ]

        if not six["detection_rate"].ge(target).all():

            raise RuntimeError(
                "Calculated threshold failed target verification."
            )

        summaries.append(summary)

    return pd.concat(
        summaries,
        ignore_index=True,
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--validation",
        type=Path,
        default=Path(
            "data/processed/validation_features.parquet"
        ),
    )

    parser.add_argument(
        "--targets",
        nargs="+",
        type=float,
        default=DEFAULT_TARGETS,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error(
            "Output already exists. Choose a new filename."
        )

    validation = pd.read_parquet(
        args.validation
    )

    results = []
    evaluated_models = set()

    for path in args.predictions:

        predictions = pd.read_csv(
            path,
            dtype={
                "sim_id": str,
                "run_id": str,
            },
        )

        summary = analyze_thresholds(
            predictions,
            validation,
            targets=args.targets,
        )

        name = summary["model_name"].iloc[0]

        if name in evaluated_models:
            raise ValueError(
                f"Duplicate candidate model: {name}"
            )

        evaluated_models.add(name)

        results.append(summary)

    results = pd.concat(
        results,
        ignore_index=True,
    )

    columns = [
        "model_name",
        "population",
        "target_detection",
        "threshold",
        "detection_rate",
        "false_positive_rate",
        "fraud_detected",
        "normal_falsely_flagged",
    ]

    print("\nSIX-HOUR VALIDATION OPERATING POINTS\n")

    print(
        results.loc[
            results["window_hours"] == 6,
            columns,
        ].to_string(index=False)
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        args.output,
        index=False,
        float_format="%.17g",
    )

    print("\nSaved:", args.output)

    print("Candidates evaluated:", len(evaluated_models))
    print("Validation-only threshold analysis.")
    print("No models trained.")
    print("No final candidate selected.")


if __name__ == "__main__":
    main()
