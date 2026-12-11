
"""Voyager - Frozen final model evaluation.

Evaluate a previously selected candidate using exported
strict 1h and 6h predictions.

This module does not train models or optimize thresholds.
"""

import argparse
import hashlib
import json
import re

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.threshold_analysis import (
    verify_partition_predictions,
    KEYS,
)

from src.evaluation.early_detection import (
    evaluate_early_detection,
)

from src.evaluation.metrics import (
    evaluate_predictions,
)


EXPECTED_WINDOWS = (1, 6)

DETECTION_TARGET = 0.80


def sha256_file(path):
    """Calculate a file hash without loading it into memory."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def validate_manifest(manifest):
    """Validate frozen evaluation settings."""

    required = {
        "model_name",
        "model_revisions",
        "windows",
        "threshold",
        "daily_alert_budget",
        "test_sha256",
    }

    missing = required - set(manifest)

    if missing:
        raise ValueError(
            f"Missing frozen settings: {sorted(missing)}"
        )

    name = manifest["model_name"]

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Invalid frozen model name.")

    if tuple(manifest["windows"]) != EXPECTED_WINDOWS:
        raise ValueError(
            "Final cumulative evaluation requires 1h and 6h."
        )

    revisions = manifest["model_revisions"]

    if not isinstance(revisions, dict):
        raise ValueError("Invalid model revisions.")

    if set(revisions) != {"1", "6"}:
        raise ValueError(
            "Frozen revisions are required for both windows."
        )

    for revision in revisions.values():

        if not isinstance(
            revision, str
        ) or not revision.strip():

            raise ValueError("Missing model revision.")

    threshold = manifest["threshold"]

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid frozen threshold.")

    budget = manifest["daily_alert_budget"]

    if (
        isinstance(budget, bool)
        or not isinstance(budget, int)
        or budget < 1
    ):
        raise ValueError("Invalid frozen alert budget.")

    test_hash = manifest["test_sha256"]

    if (
        not isinstance(test_hash, str)
        or not re.fullmatch(
            r"[0-9a-f]{64}",
            test_hash,
        )
    ):
        raise ValueError("Invalid frozen test SHA-256.")

    return manifest


def evaluate_final_predictions(
    predictions,
    reference,
    manifest,
):
    """Calculate fixed-threshold final evaluation metrics."""

    manifest = validate_manifest(manifest)

    predictions = verify_partition_predictions(
        predictions,
        reference,
        expected_split="test",
    )

    if not predictions["model_name"].eq(
        manifest["model_name"]
    ).all():
        raise ValueError(
            "Predictions do not match the frozen model."
        )

    threshold = manifest["threshold"]

    budget = manifest["daily_alert_budget"]

    # Observation-day metadata comes from the
    # trusted reference partition, not the export.

    day_columns = KEYS.copy()

    if "observation_day" in reference.columns:
        day_columns.append("observation_day")

    day_metadata = reference.loc[
        reference["window_hours"].isin(
            EXPECTED_WINDOWS
        ),
        day_columns,
    ].copy()

    for col in ["run_id", "sim_id"]:
        day_metadata[col] = (
            day_metadata[col].astype(str)
        )

    if "observation_day" not in day_metadata.columns:
        day_metadata["observation_day"] = 1

    predictions = predictions.drop(
        columns=["observation_day"],
        errors="ignore",
    ).merge(
        day_metadata,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    if predictions["observation_day"].isna().any():
        raise ValueError(
            "Missing reference observation-day metadata."
        )

    populations = {
        "new_sims": predictions.loc[
            ~predictions["seen_in_train"]
        ],

        "all_sims": predictions,
    }

    checkpoint_tables = []

    daily_tables = []

    cumulative_tables = []

    for population, frame in populations.items():

        if frame.empty:
            raise ValueError(
                f"Empty final population: {population}"
            )

        # Cumulative evaluation retains censored
        # observations with blank scores.

        _, cumulative = evaluate_early_detection(
            frame,
            threshold=threshold,
            windows_hours=EXPECTED_WINDOWS,
        )

        cumulative["population"] = population

        cumulative["fraud_prevalence"] = (
            cumulative["eligible_fraud_sims"]
            / (
                cumulative["eligible_fraud_sims"]
                + cumulative["eligible_normal_sims"]
            )
        )

        cumulative["evaluation_split"] = "test"

        cumulative_tables.append(cumulative)

        # Standard metrics use complete windows only.

        eligible = frame.loc[
            frame["is_window_complete"]
        ]

        if set(eligible["window_hours"]) != set(
            EXPECTED_WINDOWS
        ):
            raise ValueError(
                f"Missing eligible windows: {population}"
            )

        summary, daily = evaluate_predictions(
            eligible,
            threshold=threshold,
            daily_alert_budget=budget,
        )

        summary["population"] = population

        summary["fraud_prevalence"] = (
            summary["n_fraud"]
            / summary["n_examples"]
        )

        summary["evaluation_split"] = "test"

        daily["population"] = population

        daily["evaluation_split"] = "test"

        checkpoint_tables.append(summary)

        daily_tables.append(daily)

    checkpoint_metrics = pd.concat(
        checkpoint_tables,
        ignore_index=True,
    )

    cumulative_detection = pd.concat(
        cumulative_tables,
        ignore_index=True,
    )

    daily_alerts = pd.concat(
        daily_tables,
        ignore_index=True,
    )

    primary = cumulative_detection.loc[
        (
            cumulative_detection["population"]
            == "new_sims"
        )
        & (
            cumulative_detection["window_hours"]
            == 6
        )
    ].iloc[0]

    detection_rate = float(
        primary["detection_rate"]
    )

    target_met = (
        bool(detection_rate >= DETECTION_TARGET)
        if np.isfinite(detection_rate)
        else None
    )

    return {
        "checkpoint_metrics": checkpoint_metrics,

        "cumulative_detection": cumulative_detection,

        "daily_alerts": daily_alerts,

        "target_assessment": {
            "population": "new_sims",
            "window_hours": 6,
            "required_detection_rate": DETECTION_TARGET,
            "observed_detection_rate": (
                detection_rate
                if np.isfinite(detection_rate)
                else None
            ),
            "target_met": target_met,
        },
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--manifest-sha256",
        required=True,
    )

    parser.add_argument(
        "--predictions",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--test",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
    )

    args = parser.parse_args()

    # Check authorization and frozen settings
    # before accessing the test or prediction files.

    if not args.confirm_final_test:
        parser.error(
            "Explicit final-test confirmation is required."
        )

    if args.output_dir.exists():
        parser.error(
            "Final output directory already exists."
        )

    manifest_hash = sha256_file(
        args.manifest
    )

    if manifest_hash != args.manifest_sha256.lower():
        raise ValueError(
            "Frozen manifest SHA-256 mismatch."
        )

    manifest = json.loads(
        args.manifest.read_text(
            encoding="utf-8"
        )
    )

    validate_manifest(manifest)

    if sha256_file(args.test) != manifest["test_sha256"]:
        raise ValueError(
            "Reserved test dataset SHA-256 mismatch."
        )

    prediction_hash = sha256_file(
        args.predictions
    )

    reference = pd.read_parquet(
        args.test
    )

    predictions = pd.read_csv(
        args.predictions,
        dtype={
            "run_id": str,
            "sim_id": str,
        },
    )

    result = evaluate_final_predictions(
        predictions,
        reference,
        manifest,
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    for name in [
        "checkpoint_metrics",
        "cumulative_detection",
        "daily_alerts",
    ]:

        result[name].to_csv(
            args.output_dir / f"{name}.csv",
            index=False,
            float_format="%.17g",
        )

    metadata = {
        "manifest": manifest,
        "manifest_sha256": manifest_hash,
        "predictions_sha256": prediction_hash,
        "target_assessment": result[
            "target_assessment"
        ],
    }

    (
        args.output_dir / "evaluation_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nFINAL CHECKPOINT METRICS\n")

    print(
        result["checkpoint_metrics"].to_string(
            index=False
        )
    )

    print("\nFINAL CUMULATIVE DETECTION\n")

    print(
        result["cumulative_detection"].to_string(
            index=False
        )
    )

    print("\nPRIMARY SIX-HOUR TARGET\n")

    print(
        json.dumps(
            result["target_assessment"],
            indent=2,
        )
    )

    print("\nSaved:", args.output_dir)


if __name__ == "__main__":
    main()
