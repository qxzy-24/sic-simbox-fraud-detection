
"""
Voyager - SIM-Box Fraud Detection
Task H2: Data Leakage Checks

Role 5: Evaluation & XAI Specialist

PURPOSE
-------
Verify that the feature engineering and training pipeline
do not accidentally use information that would be
unavailable during real fraud detection.

Checks:
    1. Label leakage
    2. Temporal leakage
    3. Observation window boundaries
    4. Simulation isolation
    5. Model input safety
    6. Preprocessing leakage
    7. Additional metadata leakage

IMPORTANT:
    These tests use controlled fictional records but
    execute the actual project implementations.

    Passing these tests does not replace the final
    leakage audit on the complete FraudZen dataset.
"""

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.features.build_features import build_features

from src.models.baselines import get_feature_columns

from src.models.pipeline import train_and_evaluate


# =========================================================
# CONFIGURATION
# =========================================================

START = pd.Timestamp("2026-01-01T08:00:00Z")

KEY_COLUMNS = [
    "run_id",
    "sim_id",
    "window_hours",
]


# =========================================================
# HELPER: CREATE CONTROLLED CALL RECORDS
# =========================================================

def make_call_records():
    """
    Create fictional call records using the column names
    expected by the actual feature engineering pipeline.

    SIM_A and SIM_B are local SIMs.

    SIM_A first becomes active at 08:00.
    Its first 1-hour observation window ends at 09:00.
    """

    rows = [
        # run_id, minutes, type, caller, callee,
        # duration, caller cell, callee cell, fraud label

        (
            "run_A", 0, "MOC",
            "SIM_A", "SIM_B",
            30, "tower_1", "tower_2", 1,
        ),

        (
            "run_A", 10, "MOC",
            "SIM_A", "SIM_C",
            45, "tower_1", "tower_3", 1,
        ),

        (
            "run_A", 20, "MOC",
            "SIM_B", "SIM_A",
            60, "tower_2", "tower_1", 0,
        ),

        (
            "run_A", 40, "MOC",
            "SIM_A", "SIM_D",
            25, "tower_1", "tower_4", 1,
        ),

        (
            "run_A", 50, "MO-SMS",
            "SIM_B", "SIM_A",
            0, "tower_2", "tower_1", 0,
        ),
    ]

    df = pd.DataFrame(
        rows,
        columns=[
            "run_id",
            "minutes",
            "CDR_type",
            "caller_id",
            "callee_id",
            "duration_seconds",
            "cell_id",
            "current_dst_cellId",
            "is_fraud",
        ],
    )

    df["timestamp"] = (
        START
        + pd.to_timedelta(
            df.pop("minutes"),
            unit="m",
        )
    )

    df["sim_id"] = df["caller_id"]

    return df


# =========================================================
# HELPER: EXTRACT ONE SIM'S FEATURE ROW
# =========================================================

def get_sim_window(
    features,
    run_id="run_A",
    sim_id="SIM_A",
    hours=1,
):
    """
    Retrieve exactly one feature row for a particular
    SIM, simulation and observation window.
    """

    result = features.loc[
        (features["run_id"] == run_id)
        & (features["sim_id"] == sim_id)
        & (features["window_hours"] == hours)
    ]

    assert len(result) == 1, (
        f"Expected exactly one feature row for "
        f"{run_id}, {sim_id}, {hours}h."
    )

    return result.reset_index(drop=True)


# =========================================================
# TEST 1: LABEL LEAKAGE
# =========================================================

def test_features_do_not_depend_on_fraud_labels():
    """
    Changing the true fraud labels must NOT change
    any behavioral feature.

    The model should learn from calling behavior,
    not from features that already contain the answer.
    """

    original = make_call_records()

    modified = original.copy()

    # Reverse every fraud label.
    # Fraud becomes normal and normal becomes fraud.
    modified["is_fraud"] = (
        1 - modified["is_fraud"]
    )

    original_features = build_features(
        original,
        windows_hours=[1, 6, 24],
    )

    modified_features = build_features(
        modified,
        windows_hours=[1, 6, 24],
    )

    original_features = (
        original_features
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    modified_features = (
        modified_features
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    # Labels and label-derived values should not be
    # returned by the behavioral feature builder.
    assert "is_fraud" not in original_features.columns

    # Every calculated feature must remain identical.
    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )


# =========================================================
# TEST 2: TEMPORAL LEAKAGE
# =========================================================

def test_future_calls_do_not_change_earlier_features():
    """
    Calls occurring after the 1-hour checkpoint
    must not affect the 1-hour features.

    However, they should affect the 6-hour features
    if they occur within that observation window.
    """

    original = make_call_records()

    # Create 100 additional calls occurring
    # five hours after SIM_A's first activity.
    future_calls = pd.DataFrame({
        "run_id": ["run_A"] * 100,

        "sim_id": ["SIM_A"] * 100,

        "caller_id": ["SIM_A"] * 100,

        "callee_id": [
            f"FUTURE_CONTACT_{i}"
            for i in range(100)
        ],

        "CDR_type": ["MOC"] * 100,

        "timestamp": [
            START
            + pd.Timedelta(hours=5)
            + pd.Timedelta(seconds=i)
            for i in range(100)
        ],

        "duration_seconds": [120] * 100,

        "cell_id": ["future_tower"] * 100,

        "current_dst_cellId": ["tower_5"] * 100,

        "is_fraud": [1] * 100,
    })

    modified = pd.concat(
        [original, future_calls],
        ignore_index=True,
    )

    before = build_features(
        original,
        windows_hours=[1, 6, 24],
    )

    after = build_features(
        modified,
        windows_hours=[1, 6, 24],
    )

    before_1h = get_sim_window(
        before,
        hours=1,
    )

    after_1h = get_sim_window(
        after,
        hours=1,
    )

    # No feature should change at the 1h checkpoint.
    pd.testing.assert_frame_equal(
        before_1h,
        after_1h,
    )

    # Positive control:
    # The future calls SHOULD affect the 6h window.
    before_6h = get_sim_window(
        before,
        hours=6,
    )

    after_6h = get_sim_window(
        after,
        hours=6,
    )

    assert (
        after_6h["call_count"].iloc[0]
        == before_6h["call_count"].iloc[0] + 100
    )

    assert (
        after_6h["out_contacts"].iloc[0]
        == before_6h["out_contacts"].iloc[0] + 100
    )


# =========================================================
# TEST 3: OBSERVATION WINDOW BOUNDARY
# =========================================================

def test_records_at_window_cutoff_are_excluded():
    """
    The current feature pipeline uses:

        timestamp < first_activity + window_hours

    Therefore, a call occurring exactly at the
    1-hour cutoff must not enter the 1h features.

    It should appear in the later 6h window.
    """

    original = make_call_records()

    boundary_call = pd.DataFrame({
        "run_id": ["run_A"],

        "sim_id": ["SIM_A"],

        "caller_id": ["SIM_A"],

        "callee_id": ["BOUNDARY_CONTACT"],

        "CDR_type": ["MOC"],

        "timestamp": [
            START + pd.Timedelta(hours=1)
        ],

        "duration_seconds": [90],

        "cell_id": ["boundary_tower"],

        "current_dst_cellId": ["tower_6"],

        "is_fraud": [1],
    })

    modified = pd.concat(
        [original, boundary_call],
        ignore_index=True,
    )

    before = build_features(
        original,
        windows_hours=[1, 6],
    )

    after = build_features(
        modified,
        windows_hours=[1, 6],
    )

    before_1h = get_sim_window(
        before,
        hours=1,
    )

    after_1h = get_sim_window(
        after,
        hours=1,
    )

    # The boundary call must not change any 1h feature.
    pd.testing.assert_frame_equal(
        before_1h,
        after_1h,
    )

    before_6h = get_sim_window(
        before,
        hours=6,
    )

    after_6h = get_sim_window(
        after,
        hours=6,
    )

    # The same call must be included at 6h.
    assert (
        after_6h["call_count"].iloc[0]
        == before_6h["call_count"].iloc[0] + 1
    )

    assert (
        after_6h["out_contacts"].iloc[0]
        == before_6h["out_contacts"].iloc[0] + 1
    )


# =========================================================
# TEST 4: SIMULATION ISOLATION
# =========================================================

def test_features_are_isolated_between_simulation_runs():
    """
    The same SIM identifier may occur in multiple
    independent simulation runs.

    Activity in run_B must not affect features
    belonging to that SIM in run_A.
    """

    original = make_call_records()

    another_run = pd.DataFrame({
        "run_id": ["run_B"] * 50,

        # Deliberately reuse SIM_A's identifier.
        "sim_id": ["SIM_A"] * 50,

        "caller_id": ["SIM_A"] * 50,

        "callee_id": [
            f"RUN_B_CONTACT_{i}"
            for i in range(50)
        ],

        "CDR_type": ["MOC"] * 50,

        "timestamp": [
            START + pd.Timedelta(seconds=i)
            for i in range(50)
        ],

        "duration_seconds": [200] * 50,

        "cell_id": ["run_B_tower"] * 50,

        "current_dst_cellId": ["tower_7"] * 50,

        "is_fraud": [0] * 50,
    })

    combined = pd.concat(
        [original, another_run],
        ignore_index=True,
    )

    before = build_features(
        original,
        windows_hours=[1, 6, 24],
    )

    after = build_features(
        combined,
        windows_hours=[1, 6, 24],
    )

    original_run = (
        before.loc[
            before["run_id"] == "run_A"
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    combined_run = (
        after.loc[
            after["run_id"] == "run_A"
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    # All run_A features must remain unchanged.
    pd.testing.assert_frame_equal(
        original_run,
        combined_run,
    )

    # Ensure no duplicate SIM-window rows exist.
    assert not after.duplicated(
        subset=KEY_COLUMNS
    ).any()

    # Confirm run_B was actually processed.
    run_b_sim = get_sim_window(
        after,
        run_id="run_B",
        sim_id="SIM_A",
        hours=1,
    )

    assert run_b_sim["call_count"].iloc[0] == 50


# =========================================================
# TEST 5: MODEL INPUT SAFETY
# =========================================================

def test_model_excludes_identifiers_and_ground_truth():
    """
    Ground-truth labels and identifiers must not
    be selected as model input features.

    Numeric identifiers are used deliberately to
    ensure that they are explicitly excluded, rather
    than simply ignored because they are strings.
    """

    df = pd.DataFrame({
        "run_id": [101, 102, 103],

        "sim_id": [1001, 1002, 1003],

        "caller_id": [1001, 1002, 1003],

        "callee_id": [2001, 2002, 2003],

        "cell_id": [11, 12, 13],

        "timestamp": [100, 200, 300],

        "split": [0, 0, 0],

        "is_fraud": [0, 1, 0],

        # Legitimate behavioral features.
        "call_count": [5, 95, 10],

        "out_contacts": [3, 80, 5],

        "callback_share": [0.5, 0.01, 0.4],
    })

    feature_columns = get_feature_columns(df)

    forbidden_columns = {
        "run_id",
        "sim_id",
        "caller_id",
        "callee_id",
        "cell_id",
        "timestamp",
        "split",
        "is_fraud",
    }

    assert forbidden_columns.isdisjoint(
        feature_columns
    )

    assert set(feature_columns) == {
        "call_count",
        "out_contacts",
        "callback_share",
    }


# =========================================================
# TEST 6: PREPROCESSING LEAKAGE
# =========================================================

def test_preprocessing_learns_only_from_training_data(
    monkeypatch,
):
    """
    Verify the actual shared training pipeline.

    The training dataset has relatively small values.
    Validation and test datasets contain extreme values.

    Those extreme values must NOT affect:
        - the imputer's learned medians;
        - the scaler's learned means.

    monkeypatch replaces file loading with controlled
    test data, avoiding changes to real dataset files.
    """

    train_df = pd.DataFrame({
        "run_id": ["train_run"] * 4,

        "sim_id": ["A", "B", "C", "D"],

        "call_count": [
            10.0,
            20.0,
            30.0,
            np.nan,
        ],

        "mean_duration_sec": [
            10.0,
            20.0,
            30.0,
            40.0,
        ],

        "is_fraud": [0, 0, 1, 1],
    })

    validation_df = pd.DataFrame({
        "run_id": ["validation_run"] * 2,

        "sim_id": ["E", "F"],

        "call_count": [
            1000.0,
            np.nan,
        ],

        "mean_duration_sec": [
            2000.0,
            np.nan,
        ],

        "is_fraud": [0, 1],
    })

    test_df = pd.DataFrame({
        "run_id": ["test_run"] * 2,

        "sim_id": ["G", "H"],

        "call_count": [
            10000.0,
            np.nan,
        ],

        "mean_duration_sec": [
            20000.0,
            np.nan,
        ],

        "is_fraud": [0, 1],
    })

    datasets = {
        "train_features.parquet": train_df,

        "validation_features.parquet": validation_df,

        "test_features.parquet": test_df,
    }

    def fake_load_dataframe(path):
        return datasets[path.name].copy()

    # Replace the pipeline's normal file loader
    # for the duration of this test only.
    monkeypatch.setattr(
        "src.models.pipeline.load_dataframe",
        fake_load_dataframe,
    )

    result = train_and_evaluate(
        estimator=LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        scale_numeric=True,
    )

    pipeline = result["pipeline"]

    imputer = pipeline.named_steps["imputer"]

    scaler = pipeline.named_steps["scaler"]

    # Training medians:
    #
    # call_count:
    # median(10, 20, 30) = 20
    #
    # mean_duration_sec:
    # median(10, 20, 30, 40) = 25

    expected_medians = np.array([
        20.0,
        25.0,
    ])

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians,
    )

    # After imputation:
    #
    # call_count:
    # mean(10, 20, 30, 20) = 20
    #
    # mean_duration_sec:
    # mean(10, 20, 30, 40) = 25

    expected_means = np.array([
        20.0,
        25.0,
    ])

    np.testing.assert_allclose(
        scaler.mean_,
        expected_means,
    )

    # Verify that the scaler saw only the four
    # training examples.
    assert np.all(
        scaler.n_samples_seen_ == len(train_df)
    )

    # Verify the imputation and scaling stages
    # operate using the expected training features.
    assert result["feature_cols"] == [
        "call_count",
        "mean_duration_sec",
    ]


# =========================================================
# TEST 7: ADDITIONAL METADATA LEAKAGE
# =========================================================

@pytest.mark.xfail(
    reason=(
        "Known risk: get_feature_columns automatically "
        "selects numeric columns that are not explicitly "
        "excluded. Additional label-derived metadata "
        "may accidentally enter the model."
    ),
    strict=False,
    raises=AssertionError,
)
def test_model_excludes_additional_label_metadata():
    """
    Check whether newly introduced numeric metadata
    can accidentally become a model input.

    This is currently an expected failure because
    the existing implementation uses a blocklist
    rather than an explicit behavioral feature list.

    These additional columns are hypothetical.
    The test does not claim that they already exist
    in the actual FraudZen training dataset.
    """

    df = pd.DataFrame({
        "run_id": ["run_A", "run_B"],

        "sim_id": ["SIM_A", "SIM_B"],

        "is_fraud": [1, 0],

        # Additional evaluation or scenario metadata.
        "y_true": [1, 0],

        "fraud_strategy_code": [2, 0],

        "y_score": [0.95, 0.10],

        # Legitimate model features.
        "call_count": [100, 5],

        "out_contacts": [80, 3],

        "callback_share": [0.01, 0.5],
    })

    feature_columns = get_feature_columns(df)

    forbidden_columns = {
        "y_true",
        "fraud_strategy_code",
        "y_score",
    }

    leaked_columns = (
        forbidden_columns
        & set(feature_columns)
    )

    assert not leaked_columns, (
        "Forbidden metadata selected as model features: "
        f"{sorted(leaked_columns)}"
    )
