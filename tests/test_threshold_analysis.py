
"""Regression tests for validation-only threshold analysis."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.threshold_analysis import (
    analyze_thresholds,
    highest_threshold,
    verify_validation_predictions,
)


@pytest.fixture
def candidate_data():

    # SIM ID, fraud label, seen during training,
    # available observation hours, 1h score, 6h score.

    cases = [
        ("A", 1, False, 8, 0.90, 0.10),
        ("B", 1, False, 8, 0.40, 0.80),
        ("C", 1, True, 8, 0.30, 0.70),
        ("D", 0, False, 8, 0.85, 0.10),
        ("E", 0, True, 8, 0.10, 0.75),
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
                "model_name": "kumo_tabular",
                "y_score": score,
                "split": "validation",
            })

    predictions = pd.DataFrame(rows)

    validation = predictions.drop(
        columns=["model_name", "y_score"]
    ).rename(columns={
        "y_true": "is_fraud",
        "first_activity_time": "first_activity",
        "run_end_time": "run_end",
    })

    return predictions, validation


def test_exact_shared_threshold(candidate_data):

    predictions, validation = candidate_data

    result = analyze_thresholds(
        predictions,
        validation,
        targets=[0.5, 1.0],
    )

    six = result.loc[
        (result["window_hours"] == 6)
        & (result["target_detection"] == 0.5)
    ].set_index("population")

    assert six.loc[
        "new_sims", "threshold"
    ] == pytest.approx(0.8)

    # SIM A was flagged at 1h and remains detected
    # despite its lower 6h score.

    assert six.loc[
        "new_sims", "fraud_detected"
    ] == 2

    assert six.loc[
        "all_sims", "fraud_detected"
    ] == 2

    assert six.loc[
        "new_sims", "normal_falsely_flagged"
    ] == 1

    # SIM F has a high score at 1h but is censored
    # from strict six-hour evaluation.

    assert six.loc[
        "new_sims", "censored_normal_sims"
    ] == 1

    assert six.loc[
        "new_sims", "eligible_normal_sims"
    ] == 1

    assert six.loc[
        "new_sims", "fraud_prevalence"
    ] == pytest.approx(2 / 3)

    one = result.loc[
        (result["window_hours"] == 1)
        & (result["target_detection"] == 0.5)
        & (result["population"] == "new_sims")
    ].iloc[0]

    assert one["normal_falsely_flagged"] == 2

    perfect = result.loc[
        (result["window_hours"] == 6)
        & (result["target_detection"] == 1.0)
    ]

    assert perfect["threshold"].eq(0.7).all()
    assert perfect["detection_rate"].eq(1.0).all()

    assert set(result["model_name"]) == {
        "kumo_tabular"
    }


def test_tied_scores():

    scores = np.array([
        0.95, 0.80, 0.80, 0.10
    ])

    threshold = highest_threshold(
        scores,
        target=0.5,
    )

    assert threshold == pytest.approx(0.80)

    # Inclusive threshold detects both tied scores.

    assert (scores >= threshold).sum() == 3

    higher = np.nextafter(
        threshold,
        np.inf,
    )

    assert (scores >= higher).sum() == 1


@pytest.mark.parametrize(
    "problem",
    [
        "test_split",
        "missing_row",
        "duplicate_row",
        "membership_mismatch",
        "censored_score",
        "missing_complete_score",
        "incorrect_label",
        "incorrect_timestamp",
    ],
)
def test_invalid_handoff_rejected(
    candidate_data,
    problem,
):

    predictions, validation = candidate_data

    predictions = predictions.copy()

    if problem == "test_split":

        predictions["split"] = "test"

    elif problem == "missing_row":

        predictions = predictions.iloc[:-1]

    elif problem == "duplicate_row":

        predictions = pd.concat(
            [predictions, predictions.iloc[[0]]]
        )

    elif problem == "membership_mismatch":

        predictions.loc[
            0, "seen_in_train"
        ] = True

    elif problem == "censored_score":

        predictions.loc[
            ~predictions["is_window_complete"],
            "y_score",
        ] = 0.99

    elif problem == "missing_complete_score":

        predictions.loc[
            0, "y_score"
        ] = np.nan

    elif problem == "incorrect_label":

        predictions.loc[
            0, "y_true"
        ] = 0

    elif problem == "incorrect_timestamp":

        predictions.loc[
            0, "first_activity_time"
        ] += pd.Timedelta(minutes=1)

    with pytest.raises(ValueError):

        verify_validation_predictions(
            predictions,
            validation,
        )


def test_shuffled_rows_are_supported(
    candidate_data,
):

    predictions, validation = candidate_data

    expected = analyze_thresholds(
        predictions,
        validation,
        targets=[0.5, 1.0],
    )

    shuffled = predictions.sample(
        frac=1,
        random_state=44,
    )

    actual = analyze_thresholds(
        shuffled,
        validation,
        targets=[0.5, 1.0],
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
    )
