
import pytest

from src.evaluation.metrics import (
    evaluate_model,
    precision_at_k,
)


def test_precision_at_k():
    y_true = [0, 1, 0, 1, 0]
    y_score = [0.20, 0.95, 0.80, 0.90, 0.10]

    result = precision_at_k(y_true, y_score, k=3)

    assert result == pytest.approx(2 / 3)


def test_evaluate_model():
    y_true = [1, 0, 1, 0, 0]
    y_score = [0.95, 0.10, 0.85, 0.72, 0.05]

    result = evaluate_model(y_true, y_score)

    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1.0
    assert result["f1_score"] == pytest.approx(0.8)


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k([1, 0], [0.9, 0.1], k=0)


import pandas as pd
from src.evaluation.metrics import evaluate_daily_alerts


def test_daily_alerts_separate_runs():

    # Two simulation runs on the same simulated day
    data = pd.DataFrame({
        "run_id": ["Run_A"] * 3 + ["Run_B"] * 3,
        "observation_day": ["Day_1"] * 6,
        "sim_id": [
            "A1", "A2", "A3",
            "B1", "B2", "B3"
        ],
        "y_true": [1, 0, 0, 1, 1, 0],
        "y_score": [0.90, 0.80, 0.10, 0.95, 0.85, 0.20]
    })

    # Select top 2 alerts PER RUN
    results = evaluate_daily_alerts(data, k=2)

    results = results.set_index("run_id")

    # Run A: top 2 contain 1 fraud and 1 normal
    assert results.loc["Run_A", "precision_at_budget"] == 0.5

    # Run B: top 2 contain 2 fraud SIMs
    assert results.loc["Run_B", "precision_at_budget"] == 1.0

    # Each run gets its own alert budget
    assert results.loc["Run_A", "alerts_generated"] == 2
    assert results.loc["Run_B", "alerts_generated"] == 2

    # There should be 2 separate evaluation results
    assert len(results) == 2
