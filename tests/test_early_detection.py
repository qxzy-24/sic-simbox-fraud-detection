
"""
Voyager - Early Detection Tests

Tests strict 1h and 6h detection checkpoints,
cumulative detection, observation eligibility,
metadata consistency and prediction validation.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.early_detection import (
    evaluate_early_detection,
    get_first_activity,
)


# =========================================================
# TEST DATA HELPER
# =========================================================

def make_predictions(
    sim_id="SIM_A",
    run_id="Run_A",
    label=1,
    first_activity="2026-01-01T00:00:00Z",
    run_end="2026-01-02T00:00:00Z",
    scores=(0.20, 0.80),
):
    """
    Create a prediction table using the actual
    processed FraudZen metadata format.
    """

    first = pd.Timestamp(first_activity)
    end = pd.Timestamp(run_end)

    available = (
        end - first
    ).total_seconds() / 3600.0

    return pd.DataFrame({
        "model_name": ["Demo"] * 2,

        "run_id": [run_id] * 2,

        "sim_id": [sim_id] * 2,

        "first_activity": [first] * 2,

        "run_end": [end] * 2,

        "window_hours": [1, 6],

        "is_fraud": [label] * 2,

        "y_score": list(scores),

        "observed_hours": [
            min(available, 1),
            min(available, 6),
        ],

        "is_window_complete": [
            available >= 1,
            available >= 6,
        ],

        "split": ["validation"] * 2,
    })


def get_summary(summary, hours):

    return summary.loc[
        summary["window_hours"] == hours
    ].iloc[0]


# =========================================================
# TEST 1: DETECTED AT SIX HOURS
# =========================================================

def test_detected_at_six_hours():

    data = make_predictions(
        scores=(0.20, 0.80)
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert per_sim.iloc[0]["first_flag_hours"] == 6

    assert get_summary(
        summary, 1
    )["detection_rate"] == pytest.approx(0.0)

    assert get_summary(
        summary, 6
    )["detection_rate"] == pytest.approx(1.0)


# =========================================================
# TEST 2: DETECTION REMAINS CUMULATIVE
# =========================================================

def test_earlier_detection_remains_counted():

    data = make_predictions(
        scores=(0.90, 0.20)
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert per_sim.iloc[0]["first_flag_hours"] == 1

    assert not bool(
        per_sim.iloc[0]["flagged_at_6h"]
    )

    assert bool(
        per_sim.iloc[0]["flagged_by_6h"]
    )

    assert get_summary(
        summary, 6
    )["detection_rate"] == pytest.approx(1.0)


# =========================================================
# TEST 3: INCOMPLETE SIX-HOUR WINDOW
# =========================================================

def test_late_starting_sim_is_censored():

    data = make_predictions(
        sim_id="SIM_LATE",

        first_activity="2026-01-01T22:00:00Z",

        scores=(0.10, np.nan),
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert bool(
        per_sim.iloc[0]["eligible_1h"]
    )

    assert not bool(
        per_sim.iloc[0]["eligible_6h"]
    )

    six_hour = get_summary(summary, 6)

    assert six_hour["eligible_fraud_sims"] == 0
    assert six_hour["censored_fraud_sims"] == 1

    assert pd.isna(
        six_hour["detection_rate"]
    )


# =========================================================
# TEST 4: FALSE ALARMS REMAIN CUMULATIVE
# =========================================================

def test_false_alarm_remains_counted():

    data = make_predictions(
        label=0,
        scores=(0.75, 0.20),
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert per_sim.iloc[0]["first_flag_hours"] == 1

    assert get_summary(
        summary, 6
    )["false_positive_rate"] == pytest.approx(1.0)


# =========================================================
# TEST 5: NO COMPLETE OBSERVATION WINDOW
# =========================================================

def test_sim_without_complete_window_is_retained():

    data = make_predictions(
        first_activity="2026-01-01T23:30:00Z",
        scores=(np.nan, np.nan),
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert len(per_sim) == 1

    assert pd.isna(
        per_sim.iloc[0]["first_flag_hours"]
    )

    for hours in [1, 6]:

        result = get_summary(
            summary, hours
        )

        assert result["represented_fraud_sims"] == 1

        assert result["eligible_fraud_sims"] == 0

        assert result["censored_fraud_sims"] == 1

        assert pd.isna(
            result["detection_rate"]
        )


# =========================================================
# TEST 6: INCOMPLETE SCORES ARE IGNORED
# =========================================================

def test_incomplete_window_score_is_ignored():

    data = make_predictions(
        first_activity="2026-01-01T22:00:00Z",

        scores=(0.10, 0.99),
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    # The 0.99 score cannot count as a 6h flag
    # because the SIM has only 2h of observation.
    assert pd.isna(
        per_sim.iloc[0]["first_flag_hours"]
    )

    assert pd.isna(
        per_sim.iloc[0]["flagged_by_6h"]
    )

    assert get_summary(
        summary, 6
    )["fraud_detected"] == 0


# =========================================================
# TEST 7: MISSING ELIGIBLE PREDICTION
# =========================================================

def test_missing_eligible_prediction_raises():

    data = make_predictions()

    # Remove the 6h prediction even though
    # the complete observation window exists.
    data = data[
        data["window_hours"] == 1
    ]

    with pytest.raises(
        ValueError,
        match="Missing 6h predictions",
    ):
        evaluate_early_detection(data)


# =========================================================
# TEST 8: INVALID WINDOW METADATA
# =========================================================

def test_inconsistent_window_metadata_raises():

    data = make_predictions()

    data.loc[
        data["window_hours"] == 6,
        "is_window_complete"
    ] = False

    with pytest.raises(
        ValueError,
        match="Window completeness disagrees",
    ):
        evaluate_early_detection(data)


# =========================================================
# TEST 9: NO STRICT 24-HOUR EVALUATION
# =========================================================

def test_nominal_24h_window_is_rejected():

    data = make_predictions()

    data.loc[
        data["window_hours"] == 6,
        "window_hours"
    ] = 24

    with pytest.raises(
        ValueError,
        match="Evaluate nominal 24h rows separately",
    ):
        evaluate_early_detection(data)


# =========================================================
# TEST 10: FIRST ACTIVITY IN EITHER DIRECTION
# =========================================================

def test_first_activity_includes_incoming_and_sms():

    records = pd.DataFrame({
        "run_id": ["Run_A"] * 3,

        "caller_id": [
            "+SIM_B",
            "+SIM_A",
            "+SIM_A",
        ],

        "callee_id": [
            "+SIM_A",
            "+SIM_C",
            "+SIM_B",
        ],

        "CDR_type": [
            "MO-SMS",
            "MOC",
            "MOC",
        ],

        "timestamp": [
            "2026-01-01T08:00:00Z",
            "2026-01-01T09:00:00Z",
            "2026-01-01T10:00:00Z",
        ],
    })

    result = get_first_activity(records)

    sim_a = result.loc[
        result["sim_id"] == "SIM_A"
    ].iloc[0]

    assert sim_a["first_activity_time"] == (
        pd.Timestamp(
            "2026-01-01T08:00:00Z"
        )
    )


# =========================================================
# TEST 11: SIMULATION RUN ISOLATION
# =========================================================

def test_same_sim_id_in_different_runs_is_separate():

    run_a = make_predictions(
        run_id="Run_A",
        sim_id="SIM_A",
        scores=(0.80, 0.90),
    )

    run_b = make_predictions(
        run_id="Run_B",
        sim_id="SIM_A",
        scores=(0.10, 0.20),
    )

    data = pd.concat(
        [run_a, run_b],
        ignore_index=True,
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert len(per_sim) == 2

    six_hour = get_summary(
        summary, 6
    )

    assert six_hour["eligible_fraud_sims"] == 2

    assert six_hour["fraud_detected"] == 1

    assert six_hour["detection_rate"] == (
        pytest.approx(0.5)
    )


# =========================================================
# TEST 12: THRESHOLD BOUNDARY
# =========================================================

def test_score_equal_to_threshold_is_flagged():

    data = make_predictions(
        scores=(0.50, 0.20)
    )

    per_sim, summary = evaluate_early_detection(
        data,
        threshold=0.5,
    )

    assert per_sim.iloc[0]["first_flag_hours"] == 1

    assert get_summary(
        summary, 1
    )["fraud_detected"] == 1


# =========================================================
# TEST 13: MIXED DATASET SPLITS
# =========================================================

def test_mixed_splits_are_rejected():

    data = make_predictions()

    data.loc[
        data["window_hours"] == 6,
        "split"
    ] = "test"

    with pytest.raises(
        ValueError,
        match="one dataset split",
    ):
        evaluate_early_detection(data)


# =========================================================
# TEST 14: ZERO OBSERVATION TIME
# =========================================================

def test_zero_observation_time_is_censored():

    data = make_predictions(
        first_activity="2026-01-02T00:00:00Z",
        scores=(np.nan, np.nan),
    )

    per_sim, summary = evaluate_early_detection(
        data
    )

    assert len(per_sim) == 1

    assert not bool(
        per_sim.iloc[0]["eligible_1h"]
    )

    assert not bool(
        per_sim.iloc[0]["eligible_6h"]
    )

    assert get_summary(
        summary, 1
    )["censored_fraud_sims"] == 1
