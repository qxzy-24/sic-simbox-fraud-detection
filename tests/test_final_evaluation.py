
"""Final evaluation tests using fictional observations only."""

import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation.final_evaluation import (
    evaluate_final_predictions,
    validate_manifest,
    sha256_file,
    main,
)

from src.evaluation.threshold_analysis import (
    analyze_thresholds,
)


@pytest.fixture
def frozen_manifest():

    return {
        "model_name": "fictional_candidate",

        "model_revisions": {
            "1": "fictional_1h_revision",
            "6": "fictional_6h_revision",
        },

        "windows": [1, 6],

        "threshold": 0.8,

        "daily_alert_budget": 10,

        "test_sha256": "a" * 64,
    }


@pytest.fixture
def fictional_test_data():

    # SIM, label, seen, available hours, 1h score, 6h score

    cases = [
        ("A", 1, False, 8, 0.90, 0.20),
        ("B", 1, False, 8, 0.10, 0.85),
        ("C", 1, True, 8, 0.30, 0.40),
        ("D", 0, False, 8, 0.85, 0.10),
        ("E", 0, True, 8, 0.10, 0.20),
        ("F", 0, False, 2, 0.99, np.nan),
    ]

    start = pd.Timestamp(
        "2026-01-01T00:00:00Z"
    )

    rows = []

    for sim, label, seen, available, s1, s6 in cases:

        for hours, score in [(1, s1), (6, s6)]:

            rows.append({
                "run_id": "FICTIONAL_RUN",
                "sim_id": sim,
                "window_hours": hours,
                "y_true": label,
                "seen_in_train": seen,
                "first_activity_time": start,
                "run_end_time": (
                    start
                    + pd.Timedelta(hours=available)
                ),
                "observed_hours": min(
                    hours, available
                ),
                "is_window_complete": (
                    available >= hours
                ),
                "model_name": "fictional_candidate",
                "y_score": score,
                "split": "test",
                "observation_day": 1,
            })

    predictions = pd.DataFrame(rows)

    reference = predictions.drop(
        columns=["model_name", "y_score"]
    ).rename(columns={
        "y_true": "is_fraud",
        "first_activity_time": "first_activity",
        "run_end_time": "run_end",
    })

    return predictions, reference


def test_final_metrics(
    fictional_test_data,
    frozen_manifest,
):

    predictions, reference = fictional_test_data

    result = evaluate_final_predictions(
        predictions,
        reference,
        frozen_manifest,
    )

    checkpoint = result["checkpoint_metrics"]

    cumulative = result["cumulative_detection"]

    assert len(checkpoint) == 4

    assert len(cumulative) == 4

    assert checkpoint["threshold"].eq(0.8).all()

    assert cumulative["threshold"].eq(0.8).all()

    assert set(checkpoint["population"]) == {
        "new_sims",
        "all_sims",
    }

    point = checkpoint.loc[
        (checkpoint["population"] == "new_sims")
        & (checkpoint["window_hours"] == 6)
    ].iloc[0]

    by_six = cumulative.loc[
        (cumulative["population"] == "new_sims")
        & (cumulative["window_hours"] == 6)
    ].iloc[0]

    # Only B crosses the threshold at 6h.
    assert point["recall"] == 0.5

    assert point["true_positives"] == 1

    # A and B have both crossed it by 6h.
    assert by_six["detection_rate"] == 1.0

    assert by_six["fraud_detected"] == 2

    assert by_six["normal_falsely_flagged"] == 1

    assert by_six["censored_normal_sims"] == 1

    assert result["target_assessment"][
        "target_met"
    ] is True


def test_failed_target_is_reported(
    fictional_test_data,
    frozen_manifest,
):

    predictions, reference = fictional_test_data

    frozen_manifest["threshold"] = 1.0

    result = evaluate_final_predictions(
        predictions,
        reference,
        frozen_manifest,
    )

    assert result["target_assessment"][
        "target_met"
    ] is False

    assert result["target_assessment"][
        "observed_detection_rate"
    ] == 0.0


def test_test_threshold_optimization_rejected(
    fictional_test_data,
):

    predictions, reference = fictional_test_data

    with pytest.raises(ValueError):

        analyze_thresholds(
            predictions,
            reference,
        )


@pytest.mark.parametrize(
    "problem",
    [
        "validation_split",
        "missing_split",
        "wrong_model",
        "missing_prediction",
    ],
)
def test_invalid_final_exports_rejected(
    fictional_test_data,
    frozen_manifest,
    problem,
):

    predictions, reference = fictional_test_data

    if problem == "validation_split":

        predictions["split"] = "validation"

    elif problem == "missing_split":

        predictions = predictions.drop(
            columns=["split"]
        )

    elif problem == "wrong_model":

        predictions["model_name"] = "different_model"

    elif problem == "missing_prediction":

        predictions = predictions.iloc[:-1]

    with pytest.raises(ValueError):

        evaluate_final_predictions(
            predictions,
            reference,
            frozen_manifest,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("threshold", 1.5),
        ("windows", [6]),
        ("daily_alert_budget", 0),
        ("model_revisions", {"6": "only_6h"}),
        ("test_sha256", "invalid_hash"),
    ],
)
def test_invalid_manifest(
    frozen_manifest,
    field,
    value,
):

    frozen_manifest[field] = value

    with pytest.raises(ValueError):

        validate_manifest(frozen_manifest)


def test_cli_requires_confirmation(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "final_evaluation",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--manifest-sha256",
            "a" * 64,
            "--predictions",
            str(tmp_path / "predictions.csv"),
            "--test",
            str(tmp_path / "test.parquet"),
            "--output-dir",
            str(tmp_path / "results"),
        ],
    )

    # No actual files exist. The CLI must reject
    # execution before attempting to open them.

    with pytest.raises(SystemExit):

        main()

    assert not (tmp_path / "results").exists()


def test_file_hash(tmp_path):

    path = tmp_path / "fictional.txt"

    path.write_bytes(b"abc")

    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )
