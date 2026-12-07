
import pandas as pd
import pytest

from src.evaluation.early_detection import (
    evaluate_early_detection,
)


def test_detected_at_six_hours():
    """A fraud SIM first flagged at 6h counts as detected by 6h."""

    data = pd.DataFrame({
        "run_id": ["Run_A"] * 3,
        "sim_id": ["SIM_A"] * 3,
        "first_activity_time": ["2026-01-01T00:00:00Z"] * 3,
        "run_end_time": ["2026-01-02T00:00:00Z"] * 3,
        "window_hours": [1, 6, 24],
        "y_true": [1, 1, 1],
        "y_score": [0.20, 0.80, 0.90],
    })

    per_sim, summary = evaluate_early_detection(data)

    assert per_sim.iloc[0]["first_flag_hours"] == 6

    six_hour = summary.loc[
        summary["window_hours"] == 6
    ].iloc[0]

    assert six_hour["detection_rate"] == pytest.approx(1.0)


def test_late_starting_sim_is_censored():
    """A SIM with only 2h available isn't marked missed at 6h."""

    data = pd.DataFrame({
        "run_id": ["Run_A"],
        "sim_id": ["SIM_LATE"],
        "first_activity_time": ["2026-01-01T22:00:00Z"],
        "run_end_time": ["2026-01-02T00:00:00Z"],
        "window_hours": [1],
        "y_true": [1],
        "y_score": [0.10],
    })

    per_sim, summary = evaluate_early_detection(data)

    assert not bool(per_sim.iloc[0]["eligible_6h"])

    six_hour = summary.loc[
        summary["window_hours"] == 6
    ].iloc[0]

    assert six_hour["eligible_fraud_sims"] == 0
    assert six_hour["censored_fraud_sims"] == 1
    assert pd.isna(six_hour["detection_rate"])


def test_false_alarm_remains_counted():
    """A normal SIM flagged at 6h stays counted by 24h."""

    data = pd.DataFrame({
        "run_id": ["Run_A"] * 3,
        "sim_id": ["SIM_NORMAL"] * 3,
        "first_activity_time": ["2026-01-01T00:00:00Z"] * 3,
        "run_end_time": ["2026-01-02T00:00:00Z"] * 3,
        "window_hours": [1, 6, 24],
        "y_true": [0, 0, 0],
        "y_score": [0.10, 0.75, 0.20],
    })

    per_sim, summary = evaluate_early_detection(data)

    assert per_sim.iloc[0]["first_flag_hours"] == 6

    at_24h = summary.loc[
        summary["window_hours"] == 24
    ].iloc[0]

    assert at_24h["false_positive_rate"] == pytest.approx(1.0)
