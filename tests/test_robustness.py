
"""
Voyager - Robustness Evaluation Tests

Verify naive-only fitting, independent validation,
observation eligibility, approved model inputs,
and protection of the held-out test dataset.

All test datasets are fictional.
"""

import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation.robustness import (
    get_fraud_family,
    run_robustness_experiment,
    save_robustness_results,
    main,
)


# =========================================================
# 1. FICTIONAL DATASET HELPER
# =========================================================

def make_run(
    run_id,
    split,
    window_hours=24,
    advanced=False,
):
    """Create one fictional run containing both classes."""

    if advanced:

        # More overlap between normal and fraud behavior.
        counts = [5, 15, 25, 30, 20, 45, 70, 18]

        contacts = [2, 8, 15, 20, 12, 30, 50, 9]

        callbacks = [
            0.8, 0.6, 0.4, 0.3,
            0.5, 0.2, 0.1, 0.6,
        ]

    else:

        counts = [5, 10, 15, 20, 60, 80, 90, 110]

        contacts = [2, 4, 7, 10, 45, 60, 75, 90]

        callbacks = [
            0.8, 0.7, 0.6, 0.5,
            0.08, 0.04, 0.02, 0.01,
        ]

    return pd.DataFrame({
        "run_id": [run_id] * 8,

        "sim_id": [
            f"SIM_{i}" for i in range(8)
        ],

        "window_hours": [window_hours] * 8,

        "split": [split] * 8,

        "is_window_complete": [
            window_hours != 24
        ] * 8,

        "is_fraud": [
            0, 0, 0, 0, 1, 1, 1, 1,
        ],

        "call_count": counts,

        "out_contacts": contacts,

        "callback_share": callbacks,

        # This metadata must never enter the model.
        "fraud_strategy_code": [
            2 if advanced else 1
        ] * 8,

        "y_true": [
            0, 0, 0, 0, 1, 1, 1, 1,
        ],
    })


@pytest.fixture
def datasets():

    train = pd.concat([

        make_run(
            "all_naive/train_a",
            "train",
        ),

        make_run(
            "all_naive/train_b",
            "train",
        ),

        make_run(
            "advanced_traffic/train_a",
            "train",
            advanced=True,
        ),

    ], ignore_index=True)

    validation = pd.concat([

        make_run(
            "all_naive/validation_a",
            "validation",
        ),

        make_run(
            "advanced_mobility/validation_a",
            "validation",
            advanced=True,
        ),

        make_run(
            "advanced_social/validation_a",
            "validation",
            advanced=True,
        ),

        make_run(
            "advanced_traffic/validation_a",
            "validation",
            advanced=True,
        ),

        make_run(
            "all_advanced/validation_a",
            "validation",
            advanced=True,
        ),

    ], ignore_index=True)

    return train, validation


# =========================================================
# TEST 1: CORRECT FRAUD FAMILY CLASSIFICATION
# =========================================================

def test_fraud_family_classification():

    assert get_fraud_family(
        "all_naive/all_naive_12%_100sims"
    ) == "all_naive"

    assert get_fraud_family(
        "advanced_mobility/mobility_12%_100sims"
    ) == "advanced_mobility"

    assert get_fraud_family(
        "advanced_traffic/traffic_3%_50sims"
    ) == "advanced_traffic"

    assert get_fraud_family(
        "all_advanced/advanced_3%_50sims_3"
    ) == "all_advanced"

    with pytest.raises(
        ValueError,
        match="Unknown fraud scenario",
    ):

        get_fraud_family(
            "unknown_scenario/run"
        )


# =========================================================
# TEST 2: TRAIN ONLY ON NAIVE SIMULATIONS
# =========================================================

def test_naive_only_training(datasets):

    train, validation = datasets

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
    )

    info = result["training_info"]

    assert info["n_training_runs"] == 2

    assert info["n_training_sims"] == 16

    assert info["n_training_fraud"] == 8

    assert info[
        "excluded_advanced_training_runs"
    ] == 1

    assert all(
        run_id.startswith("all_naive/")
        for run_id in info["training_runs"]
    )

    # Check that preprocessing was fitted on
    # naive training data only.

    naive = train.loc[
        train["run_id"].str.startswith(
            "all_naive/"
        )
    ]

    expected_medians = naive[
        result["feature_columns"]
    ].median().to_numpy()

    actual_medians = (
        result["pipeline"]
        .named_steps["imputer"]
        .statistics_
    )

    np.testing.assert_allclose(
        actual_medians,
        expected_medians,
    )


# =========================================================
# TEST 3: ADVANCED TRAINING DOES NOT INFLUENCE FITTING
# =========================================================

def test_advanced_training_cannot_influence_model(
    datasets,
):

    train, validation = datasets

    original = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
    )

    modified_train = train.copy()

    advanced_mask = (
        modified_train["run_id"]
        .str.startswith("advanced_traffic/")
    )

    modified_train.loc[
        advanced_mask,
        "call_count",
    ] = 100000

    modified_train.loc[
        advanced_mask,
        "out_contacts",
    ] = 50000

    modified = run_robustness_experiment(
        modified_train,
        validation,
        model_name="logreg",
    )

    features = original["feature_columns"]

    original_scores = (
        original["pipeline"]
        .predict_proba(validation[features])[:, 1]
    )

    modified_scores = (
        modified["pipeline"]
        .predict_proba(validation[features])[:, 1]
    )

    np.testing.assert_allclose(
        original_scores,
        modified_scores,
    )


# =========================================================
# TEST 4: APPROVED MODEL FEATURES ONLY
# =========================================================

def test_robustness_excludes_metadata(datasets):

    train, validation = datasets

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
    )

    assert result["feature_columns"] == [
        "call_count",
        "out_contacts",
        "callback_share",
    ]

    forbidden = {
        "run_id",
        "sim_id",
        "split",
        "window_hours",
        "is_window_complete",
        "scenario_family",
        "is_fraud",
        "fraud_strategy_code",
        "y_true",
    }

    assert not (
        forbidden & set(result["feature_columns"])
    )


# =========================================================
# TEST 5: EXPECTED VALIDATION GROUPS AND METRICS
# =========================================================

def test_validation_groups_and_metrics(datasets):

    train, validation = datasets

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
        daily_alert_budget=2,
    )

    summary = result["summary"].set_index(
        "scenario_group"
    )

    assert set(summary.index) == {
        "naive",
        "advanced_combined",
        "advanced_mobility",
        "advanced_social",
        "advanced_traffic",
        "all_advanced",
    }

    assert summary.loc[
        "naive", "evaluated_runs"
    ] == 1

    assert summary.loc[
        "advanced_combined", "evaluated_runs"
    ] == 4

    assert summary.loc[
        "advanced_combined", "n_examples"
    ] == 32

    assert summary.loc[
        "advanced_combined", "n_fraud"
    ] == 16

    # Top-2 per run, not Top-2 globally.
    assert summary.loc[
        "advanced_combined", "alerts_generated"
    ] == 8

    assert summary["evaluation_split"].eq(
        "validation"
    ).all()

    comparison = result[
        "comparison"
    ].set_index("metric")

    expected_difference = (

        summary.loc["advanced_combined", "pr_auc"]

        - summary.loc["naive", "pr_auc"]
    )

    assert comparison.loc[
        "pr_auc",
        "advanced_minus_naive",
    ] == pytest.approx(expected_difference)


# =========================================================
# TEST 6: INCOMPLETE STRICT WINDOWS ARE EXCLUDED
# =========================================================

def test_incomplete_windows_are_excluded(datasets):

    train, validation = datasets

    train = train.assign(
        window_hours=6,
        is_window_complete=True,
    )

    validation = validation.assign(
        window_hours=6,
        is_window_complete=True,
    )

    # Exclude one naive training fraud SIM.
    train.loc[
        (train["run_id"] == "all_naive/train_a")
        & (train["sim_id"] == "SIM_4"),
        "is_window_complete",
    ] = False

    # Exclude one advanced validation fraud SIM.
    validation.loc[
        (
            validation["run_id"]
            == "advanced_traffic/validation_a"
        )
        & (validation["sim_id"] == "SIM_4"),
        "is_window_complete",
    ] = False

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
        window_hours=6,
    )

    assert result["training_info"][
        "n_training_sims"
    ] == 15

    advanced = result["summary"].loc[
        result["summary"]["scenario_group"]
        == "advanced_combined"
    ].iloc[0]

    assert advanced["represented_sims"] == 32

    assert advanced["n_examples"] == 31

    assert advanced[
        "excluded_incomplete_fraud"
    ] == 1


# =========================================================
# TEST 7: END-OF-DAY OBSERVATIONS ARE RETAINED
# =========================================================

def test_end_of_day_retains_partial_windows(datasets):

    train, validation = datasets

    assert not train[
        "is_window_complete"
    ].any()

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
        window_hours=24,
    )

    assert result["training_info"][
        "n_training_sims"
    ] == 16

    assert result["summary"][
        "excluded_incomplete_sims"
    ].eq(0).all()


# =========================================================
# TEST 8: OVERLAPPING RUNS ARE REJECTED
# =========================================================

def test_overlapping_runs_are_rejected(datasets):

    train, validation = datasets

    validation = validation.copy()

    validation.loc[
        validation["run_id"]
        == "all_naive/validation_a",
        "run_id",
    ] = "all_naive/train_a"

    with pytest.raises(
        ValueError,
        match="run overlap",
    ):

        run_robustness_experiment(
            train,
            validation,
            model_name="logreg",
        )


# =========================================================
# TEST 9: RELATED VARIANTS ARE KEPT SEPARATE
# =========================================================

def test_related_run_overlap_is_rejected(datasets):

    train, validation = datasets

    validation = validation.copy()

    validation.loc[
        validation["run_id"]
        == "all_naive/validation_a",
        "run_id",
    ] = "all_naive/train_a_3"

    with pytest.raises(
        ValueError,
        match="Related simulation variants",
    ):

        run_robustness_experiment(
            train,
            validation,
            model_name="logreg",
        )


# =========================================================
# TEST 10: HELD-OUT TEST ROWS ARE REJECTED
# =========================================================

def test_held_out_rows_are_rejected(datasets):

    train, validation = datasets

    invalid_validation = validation.assign(
        split="test"
    )

    with pytest.raises(
        ValueError,
        match="Expected only validation rows",
    ):

        run_robustness_experiment(
            train,
            invalid_validation,
            model_name="logreg",
        )


# =========================================================
# TEST 11: HISTOGRAM GRADIENT BOOSTING SUPPORT
# =========================================================

def test_hist_gradient_boosting_robustness(datasets):

    train, validation = datasets

    result = run_robustness_experiment(
        train,
        validation,
        model_name="hist_gb",
    )

    assert result["training_info"][
        "model_name"
    ] == "hist_gb"

    assert result["summary"][
        "pr_auc"
    ].between(0, 1).all()

    assert result["summary"][
        "roc_auc"
    ].between(0, 1).all()


# =========================================================
# TEST 12: RESULT EXPORT
# =========================================================

def test_robustness_result_export(
    datasets,
    tmp_path,
):

    train, validation = datasets

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
    )

    paths = save_robustness_results(
        result,
        output_dir=tmp_path,
    )

    assert set(paths) == {
        "summary",
        "daily_details",
        "comparison",
    }

    for path in paths.values():

        assert path.exists()

        assert path.suffix == ".csv"

    loaded = pd.read_csv(
        paths["summary"]
    )

    assert len(loaded) == 6

    assert loaded["evaluation_split"].eq(
        "validation"
    ).all()


# =========================================================
# TEST 13: CLI NEVER LOADS THE HELD-OUT TEST FILE
# =========================================================

def test_cli_reads_only_train_and_validation(
    datasets,
    tmp_path,
    monkeypatch,
):

    train, validation = datasets

    reads = []

    def fake_read_parquet(path):

        filename = path.name

        reads.append(filename)

        if filename == "train_features.parquet":

            return train.copy()

        if filename == "validation_features.parquet":

            return validation.copy()

        pytest.fail(
            f"Unexpected dataset read: {filename}"
        )

    monkeypatch.setattr(
        "src.evaluation.robustness.pd.read_parquet",
        fake_read_parquet,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "robustness",
            "--model",
            "logreg",
            "--processed-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "results"),
        ],
    )


    main()

    assert reads == [
        "train_features.parquet",
        "validation_features.parquet",
    ]


# =========================================================
# H4 UPDATED PROTOCOL TESTS
# =========================================================

@pytest.fixture
def isolated_populations(datasets):

    train, validation = datasets

    train = train.copy()
    validation = validation.copy()

    advanced = train["run_id"].str.startswith(
        "advanced_"
    )

    # These subscribers appear only in advanced
    # training, not in the naive fitting population.

    advanced_only_ids = {
        "SIM_0": "ADV_ONLY_NORMAL",
        "SIM_4": "ADV_ONLY_FRAUD",
    }

    train.loc[advanced, "sim_id"] = (
        train.loc[advanced, "sim_id"]
        .replace(advanced_only_ids)
    )

    validation["sim_id"] = (
        validation["sim_id"].replace({
            "SIM_0": "ADV_ONLY_NORMAL",
            "SIM_4": "ADV_ONLY_FRAUD",
            "SIM_1": "NEW_NORMAL",
            "SIM_5": "NEW_FRAUD",
        })
    )

    validation["seen_in_train"] = (
        validation["sim_id"].isin(
            set(train["sim_id"])
        )
    )

    return train, validation


def test_updated_robustness_populations(
    isolated_populations,
):

    train, validation = isolated_populations

    result = run_robustness_experiment(
        train,
        validation,
        model_name="logreg",
        dual_population=True,
        daily_alert_budget=2,
    )

    summary = result["summary"]

    assert len(summary) == 18

    assert set(summary["population"]) == {
        "new_sims",
        "all_sims",
        "naive_fit_unseen",
    }

    naive = summary.loc[
        summary["scenario_group"] == "naive"
    ].set_index("population")

    assert naive.loc[
        "new_sims", "n_examples"
    ] == 2

    assert naive.loc[
        "naive_fit_unseen", "n_examples"
    ] == 4

    assert naive.loc[
        "all_sims", "n_examples"
    ] == 8

    assert set(
        result["daily_details"]["population"]
    ) == set(summary["population"])

    assert set(
        result["comparison"]["population"]
    ) == set(summary["population"])

    for population in summary["population"].unique():

        rows = summary.loc[
            summary["population"] == population
        ].set_index("scenario_group")

        expected = (
            rows.loc["advanced_combined", "pr_auc"]
            - rows.loc["naive", "pr_auc"]
        )

        comparison = result["comparison"]

        actual = comparison.loc[
            (comparison["population"] == population)
            & (comparison["metric"] == "pr_auc"),
            "advanced_minus_naive",
        ].iloc[0]

        assert actual == pytest.approx(expected)


def test_updated_robustness_rejects_bad_membership(
    isolated_populations,
):

    train, validation = isolated_populations

    validation = validation.copy()

    validation.loc[
        0, "seen_in_train"
    ] = not bool(
        validation.loc[0, "seen_in_train"]
    )

    with pytest.raises(
        ValueError,
        match="does not match the training split",
    ):

        run_robustness_experiment(
            train,
            validation,
            model_name="logreg",
            dual_population=True,
        )


@pytest.mark.parametrize(
    "model_name",
    ["xgboost", "catboost"],
)
def test_boosted_robustness(
    isolated_populations,
    model_name,
):

    pytest.importorskip(model_name)

    train, validation = isolated_populations

    result = run_robustness_experiment(
        train,
        validation,
        model_name=model_name,
        dual_population=True,
    )

    summary = result["summary"]
    info = result["training_info"]

    assert len(summary) == 18

    assert info["n_training_runs"] == 2

    assert info["n_training_sims"] == 16

    assert info["n_training_fraud"] == 8

    assert all(
        run_id.startswith("all_naive/")
        for run_id in info["training_runs"]
    )

    assert summary["pr_auc"].between(
        0, 1
    ).all()

    assert summary["roc_auc"].between(
        0, 1
    ).all()

    assert summary["false_positive_rate"].between(
        0, 1
    ).all()

    assert summary["evaluation_split"].eq(
        "validation"
    ).all()

    assert "seen_in_train" not in (
        result["feature_columns"]
    )

    naive = train.loc[
        train["run_id"].str.startswith(
            "all_naive/"
        )
    ]

    expected_medians = naive[
        result["feature_columns"]
    ].median().to_numpy()

    actual_medians = (
        result["pipeline"]
        .named_steps["imputer"]
        .statistics_
    )

    np.testing.assert_allclose(
        actual_medians,
        expected_medians,
    )



