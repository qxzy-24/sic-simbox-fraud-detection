
import pandas as pd
import pytest

from src.models.kumo_context import build_class_balanced_context


@pytest.fixture
def training_data():
    """Create synthetic training data for context tests."""

    rows = []

    for window in [1, 6, 24]:
        for i in range(200):
            rows.append({
                "run_id": f"run_{i // 50}",
                "sim_id": f"sim_{window}_{i}",
                "window_hours": window,
                "is_fraud": i % 2,
                "split": "train",
                "call_count": i + 1,
                "mean_duration_sec": float(i + 10),
            })

    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "positive_share, expected_fraud, expected_normal",
    [
        (0.10, 10, 90),
        (0.25, 25, 75),
        (0.50, 50, 50),
    ],
)
def test_context_class_balance(
    training_data,
    positive_share,
    expected_fraud,
    expected_normal,
):
    """Check the requested Normal/SIM-Box ratio."""

    context = build_class_balanced_context(
        training_data,
        context_size=100,
        positive_share=positive_share,
        window_hours=1,
        random_state=44,
    )

    assert len(context) == 100
    assert (context["is_fraud"] == 1).sum() == expected_fraud
    assert (context["is_fraud"] == 0).sum() == expected_normal


def test_context_uses_training_rows_only(training_data):
    """Reject validation or test rows."""

    training_data.loc[0, "split"] = "validation"

    with pytest.raises(ValueError, match="training rows only"):
        build_class_balanced_context(
            training_data,
            context_size=100,
            positive_share=0.25,
            window_hours=1,
        )


def test_context_contains_only_requested_window(training_data):
    """Check that windows are not mixed."""

    context = build_class_balanced_context(
        training_data,
        context_size=100,
        positive_share=0.25,
        window_hours=6,
    )

    assert context["window_hours"].nunique() == 1
    assert context["window_hours"].iloc[0] == 6


def test_context_is_reproducible(training_data):
    """The same seed should produce the same context."""

    first = build_class_balanced_context(
        training_data,
        context_size=100,
        positive_share=0.25,
        window_hours=1,
        random_state=44,
    )

    second = build_class_balanced_context(
        training_data,
        context_size=100,
        positive_share=0.25,
        window_hours=1,
        random_state=44,
    )

    pd.testing.assert_frame_equal(first, second)


def test_context_rejects_duplicate_sim_observations(training_data):
    """A SIM must not appear twice in the selected run/window."""

    duplicate = training_data.iloc[[0]]
    invalid_data = pd.concat(
        [training_data, duplicate],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate SIM observations"):
        build_class_balanced_context(
            invalid_data,
            context_size=100,
            positive_share=0.25,
            window_hours=1,
        )


def test_context_rejects_insufficient_fraud_rows(training_data):
    """Fail clearly when the requested fraud count is unavailable."""

    training_data["is_fraud"] = 0

    with pytest.raises(ValueError, match="Not enough SIM-Box rows"):
        build_class_balanced_context(
            training_data,
            context_size=100,
            positive_share=0.25,
            window_hours=1,
        )
