
"""Regression tests for the extended H2 leakage audit."""

import numpy as np
import pandas as pd

from src.evaluation.leakage_audit import (
    AuditResults,
    audit_subscribers,
    audit_data_volume,
    audit_historical_exposure,
    count_exact_copies,
    build_population_summary,
)


# =========================================================
# 1. TEST FIXTURES
# =========================================================

def make_frame(split, numbers, seen, labels=None):

    return pd.DataFrame({
        "run_id": [f"{split}_run"] * len(numbers),
        "sim_id": numbers,
        "window_hours": [24] * len(numbers),
        "seen_in_train": seen,
        "split": [split] * len(numbers),
        "is_fraud": (
            labels if labels is not None
            else [0] * len(numbers)
        ),
        "call_count": [10] * len(numbers),
        "is_window_complete": [False] * len(numbers),
    })


def make_datasets():

    return {
        "train": make_frame(
            "train",
            ["A", "B"],
            [True, True],
        ),
        "validation": make_frame(
            "validation",
            ["A", "C"],
            [True, False],
        ),
        "test": make_frame(
            "test",
            ["B", "D"],
            [True, False],
        ),
    }


def volume_frame(values):

    return pd.DataFrame({
        "run_id": ["run_a"] * 3,
        "sim_id": ["A"] * 3,
        "window_hours": [1, 6, 24],
        "data_volume": values,
    })


# =========================================================
# 2. SUBSCRIBER ISOLATION TESTS
# =========================================================

def test_correct_subscriber_flags():

    results = AuditResults()

    valid = audit_subscribers(
        make_datasets(),
        results,
    )

    assert valid
    assert results.failed == 0


def test_false_unseen_flag_detected():

    datasets = make_datasets()

    datasets["validation"].loc[
        0, "seen_in_train"
    ] = False

    results = AuditResults()

    valid = audit_subscribers(
        datasets,
        results,
    )

    assert not valid
    assert results.failed > 0


def test_false_seen_flag_detected():

    datasets = make_datasets()

    datasets["validation"].loc[
        1, "seen_in_train"
    ] = True

    results = AuditResults()

    valid = audit_subscribers(
        datasets,
        results,
    )

    assert not valid
    assert results.failed > 0


def test_missing_seen_metadata_detected():

    datasets = make_datasets()

    datasets["validation"] = (
        datasets["validation"]
        .drop(columns=["seen_in_train"])
    )

    results = AuditResults()

    valid = audit_subscribers(
        datasets,
        results,
    )

    assert not valid
    assert results.failed > 0


def test_string_flags_are_rejected():

    datasets = make_datasets()

    datasets["validation"]["seen_in_train"] = [
        "True",
        "False",
    ]

    results = AuditResults()

    valid = audit_subscribers(
        datasets,
        results,
    )

    assert not valid
    assert results.failed > 0


def test_seen_fraud_is_reported():

    datasets = make_datasets()

    datasets["validation"].loc[
        0, "is_fraud"
    ] = 1

    results = AuditResults()

    valid = audit_subscribers(
        datasets,
        results,
    )

    assert valid
    assert results.failed == 0
    assert results.warnings == 1


def test_shared_validation_test_numbers_warn():

    datasets = make_datasets()

    datasets["test"].loc[
        1, "sim_id"
    ] = "C"

    results = AuditResults()

    valid = audit_subscribers(
        datasets,
        results,
    )

    assert valid
    assert results.failed == 0
    assert results.warnings == 1


# =========================================================
# 3. EXACT COPY TESTS
# =========================================================

def test_exact_copy_requires_same_number():

    datasets = make_datasets()

    copies, total = count_exact_copies(
        datasets["train"],
        datasets["validation"],
        ["call_count"],
    )

    assert copies == 1
    assert total == 2


def test_changed_feature_is_not_an_exact_copy():

    datasets = make_datasets()

    datasets["validation"].loc[
        0, "call_count"
    ] = 20

    copies, total = count_exact_copies(
        datasets["train"],
        datasets["validation"],
        ["call_count"],
    )

    assert copies == 0
    assert total == 2


# =========================================================
# 4. DATA VOLUME TESTS
# =========================================================

def test_valid_cumulative_data_volume():

    results = AuditResults()

    audit_data_volume(
        {"train": volume_frame([10, 30, 50])},
        results,
    )

    assert results.failed == 0


def test_decreasing_data_volume_detected():

    results = AuditResults()

    audit_data_volume(
        {"train": volume_frame([10, 30, 20])},
        results,
    )

    assert results.failed > 0


def test_negative_data_volume_detected():

    results = AuditResults()

    audit_data_volume(
        {"train": volume_frame([-1, 30, 50])},
        results,
    )

    assert results.failed > 0


def test_nonfinite_data_volume_detected():

    results = AuditResults()

    audit_data_volume(
        {"train": volume_frame([10, np.inf, 50])},
        results,
    )

    assert results.failed > 0


def test_missing_data_volume_detected():

    frame = volume_frame([10, 30, 50])

    frame = frame.drop(
        columns=["data_volume"]
    )

    results = AuditResults()

    audit_data_volume(
        {"train": frame},
        results,
    )

    assert results.failed > 0


# =========================================================
# 5. HISTORICAL EXPOSURE TESTS
# =========================================================

def test_historical_exposure_detected():

    results = AuditResults()

    exposed = audit_historical_exposure(
        {"run_a", "run_b", "run_c"},
        {
            "train": {"run_a"},
            "validation": {"run_b"},
            "test": {"run_c"},
        },
        results,
    )

    assert exposed == {"run_a", "run_b"}
    assert results.warnings == 1
    assert results.failed == 0


def test_no_historical_exposure():

    results = AuditResults()

    exposed = audit_historical_exposure(
        {"run_c"},
        {
            "train": {"run_a"},
            "validation": {"run_b"},
            "test": {"run_c"},
        },
        results,
    )

    assert exposed == set()
    assert results.failed == 0
    assert results.warnings == 0


# =========================================================
# 6. EVALUATION POPULATION TESTS
# =========================================================

def test_population_summary_and_censoring():

    datasets = make_datasets()

    base = datasets["validation"].copy()

    base.loc[1, "is_fraud"] = 1

    one_hour = base.assign(
        window_hours=1,
        is_window_complete=True,
    )

    six_hour = base.assign(
        window_hours=6,
        is_window_complete=[True, False],
    )

    datasets["validation"] = pd.concat(
        [one_hour, six_hour, base],
        ignore_index=True,
    )

    summary = build_population_summary(
        datasets
    )

    new_one = summary.loc[
        summary["split"].eq("validation")
        & summary["window_hours"].eq(1)
        & summary["population"].eq("new_sims")
    ].iloc[0]

    assert new_one["eligible_sims"] == 1
    assert new_one["eligible_fraud"] == 1
    assert new_one["fraud_prevalence"] == 1.0

    new_six = summary.loc[
        summary["split"].eq("validation")
        & summary["window_hours"].eq(6)
        & summary["population"].eq("new_sims")
    ].iloc[0]

    assert new_six["represented_sims"] == 1
    assert new_six["eligible_sims"] == 0
    assert new_six["censored_fraud"] == 1
    assert np.isnan(new_six["fraud_prevalence"])

    new_eod = summary.loc[
        summary["split"].eq("validation")
        & summary["window_hours"].eq(24)
        & summary["population"].eq("new_sims")
    ].iloc[0]

    assert new_eod["eligible_sims"] == 1
    assert new_eod["eligible_fraud"] == 1
    assert new_eod["censored_sims"] == 0
