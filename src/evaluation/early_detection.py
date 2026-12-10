
"""
Voyager - SIM-Box Fraud Detection
Early Detection Evaluation Module

Role 5: Evaluation & XAI Specialist

PURPOSE
-------
Measure how early the model flags fraudulent SIMs.

OBSERVATION METHODOLOGY
-----------------------
The observation clock starts at each SIM's first
observed activity in either direction, including
voice calls, SMS and data records.

Strict early-detection checkpoints:
    1 hour
    6 hours

The nominal 24-hour feature window is treated as
a separate end-of-day assessment using metrics.py.

Only complete observation windows are eligible
for strict early-detection evaluation.

Detection is cumulative:
    A SIM flagged at 1h remains counted as detected
    by 6h, even if its later score decreases.

The default classification threshold is 0.5.

This module evaluates predictions.
It does not train models or build behavioral features.
"""

import numpy as np
import pandas as pd


DEFAULT_WINDOWS = (1, 6)
DEFAULT_THRESHOLD = 0.5

SIM_KEYS = [
    "model_name",
    "run_id",
    "sim_id",
]


# =========================================================
# 1. FIRST ACTIVITY
# =========================================================

def get_first_activity(
    records,
    local_prefix=None,
    run_hours=24,
):
    """
    Find the first observed activity of each SIM.

    Both caller and callee roles are considered.
    All record types are included.

    For real processed datasets, use the existing
    first_activity column instead of recalculating it.

    Returns:
        run_id
        sim_id
        first_activity_time
    """

    required = [
        "run_id",
        "caller_id",
        "callee_id",
        "timestamp",
    ]

    missing = [
        col for col in required
        if col not in records.columns
    ]

    if missing:
        raise ValueError(
            f"Missing record columns: {missing}"
        )

    work = records[required].copy()

    work["timestamp"] = pd.to_datetime(
        work["timestamp"],
        errors="coerce",
        utc=True,
    )

    work = work.dropna(
        subset=["run_id", "timestamp"]
    )

    # Apply the same strict observation cap used
    # by the behavioral feature builders.
    if run_hours is not None:

        if run_hours <= 0:
            raise ValueError(
                "run_hours must be positive."
            )

        run_start = (
            work.groupby("run_id")["timestamp"]
            .transform("min")
        )

        work = work[
            work["timestamp"]
            < run_start + pd.Timedelta(hours=run_hours)
        ]

    # Consider the SIM on both sides of each record.
    outgoing = work[
        ["run_id", "caller_id", "timestamp"]
    ].rename(
        columns={"caller_id": "sim_id"}
    )

    incoming = work[
        ["run_id", "callee_id", "timestamp"]
    ].rename(
        columns={"callee_id": "sim_id"}
    )

    activity = pd.concat(
        [outgoing, incoming],
        ignore_index=True,
    )

    activity = activity.dropna(
        subset=["sim_id"]
    )

    activity["sim_id"] = (
        activity["sim_id"]
        .astype(str)
        .str.strip()
        .str.lstrip("+")
    )

    activity = activity[
        ~activity["sim_id"]
        .str.lower()
        .isin(["", "nan", "none", "unknown"])
    ]

    if local_prefix is not None:
        activity = activity[
            activity["sim_id"]
            .str.startswith(local_prefix)
        ]

    first_activity = (
        activity.groupby(
            ["run_id", "sim_id"],
            as_index=False,
        )["timestamp"]
        .min()
        .rename(
            columns={
                "timestamp": "first_activity_time"
            }
        )
    )

    return first_activity


# =========================================================
# 2. PREPARE AND VALIDATE PREDICTIONS
# =========================================================

def _prepare_predictions(
    predictions,
    windows,
):
    """
    Validate the prediction table and normalize
    Lina's processed-dataset column names.

    Incomplete windows may have missing scores.
    Complete windows must have valid scores.
    """

    if predictions.empty:
        raise ValueError(
            "Prediction table is empty."
        )

    df = predictions.copy().reset_index(drop=True)

    # Support the actual processed dataset names
    # while preserving the original evaluation API.
    aliases = {
        "first_activity": "first_activity_time",
        "run_end": "run_end_time",
        "is_fraud": "y_true",
    }

    for original, canonical in aliases.items():
        if original in df.columns and canonical not in df.columns:
            df = df.rename(
                columns={original: canonical}
            )

    if "model_name" not in df.columns:
        df["model_name"] = "Model"

    required = [
        "model_name",
        "run_id",
        "sim_id",
        "first_activity_time",
        "run_end_time",
        "window_hours",
        "y_true",
        "y_score",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    # Scores are allowed to be missing for
    # incomplete observation windows.
    required_non_null = [
        col for col in required
        if col != "y_score"
    ]

    if df[required_non_null].isna().any().any():
        raise ValueError(
            "Missing required prediction metadata."
        )

    # Do not mix train, validation and test.
    if "split" in df.columns:
        if (
            df["split"].isna().any()
            or df["split"].nunique() != 1
        ):
            raise ValueError(
                "Evaluate only one dataset split at a time."
            )

    # Validate labels.
    df["y_true"] = pd.to_numeric(
        df["y_true"],
        errors="coerce",
    )

    if not df["y_true"].isin([0, 1]).all():
        raise ValueError(
            "Actual labels must be 0 or 1."
        )

    df["y_true"] = df["y_true"].astype(int)

    # Validate observation checkpoints.
    df["window_hours"] = pd.to_numeric(
        df["window_hours"],
        errors="coerce",
    )

    if not df["window_hours"].isin(windows).all():
        raise ValueError(
            f"Window hours must be among {windows}. "
            "Evaluate nominal 24h rows separately."
        )

    df["window_hours"] = (
        df["window_hours"].astype(int)
    )

    # Validate observation timestamps.
    time_columns = [
        "first_activity_time",
        "run_end_time",
    ]

    for col in time_columns:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce",
            utc=True,
        )

    if df[time_columns].isna().any().any():
        raise ValueError(
            "Invalid observation timestamps."
        )

    # A SIM first observed at the final recorded
    # timestamp is valid but has zero available hours.
    if (
        df["run_end_time"]
        < df["first_activity_time"]
    ).any():
        raise ValueError(
            "Run end occurs before first activity."
        )

    # Prevent duplicate predictions.
    key_columns = SIM_KEYS + ["window_hours"]

    if df.duplicated(key_columns).any():
        raise ValueError(
            "Duplicate predictions for a SIM/checkpoint."
        )

    # Calculate available observation time.
    available_time = (
        df["run_end_time"]
        - df["first_activity_time"]
    )

    requested_time = pd.to_timedelta(
        df["window_hours"],
        unit="h",
    )

    complete = available_time >= requested_time

    # Verify Lina's metadata against the timestamps.
    if "is_window_complete" in df.columns:

        if not df["is_window_complete"].isin(
            [True, False]
        ).all():
            raise ValueError(
                "Invalid window completeness values."
            )

        if not (
            df["is_window_complete"].astype(bool)
            == complete
        ).all():
            raise ValueError(
                "Window completeness disagrees with timestamps."
            )

    if "observed_hours" in df.columns:

        actual_hours = (
            available_time.dt.total_seconds()
            / 3600.0
        )

        expected_hours = np.minimum(
            actual_hours.to_numpy(),
            df["window_hours"].to_numpy(),
        )

        supplied_hours = pd.to_numeric(
            df["observed_hours"],
            errors="coerce",
        )

        if not np.allclose(
            supplied_hours.to_numpy(dtype=float),
            expected_hours,
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                "Observed hours disagree with timestamps."
            )

    df["is_window_complete"] = complete

    # Scores from incomplete windows must not
    # influence strict early-detection results.
    df["y_score"] = pd.to_numeric(
        df["y_score"],
        errors="coerce",
    )

    df.loc[
        ~complete,
        "y_score"
    ] = np.nan

    eligible_scores = df.loc[
        complete,
        "y_score"
    ].to_numpy(dtype=float)

    if not np.isfinite(eligible_scores).all():
        raise ValueError(
            "Complete windows require valid fraud scores."
        )

    if (
        (eligible_scores < 0)
        | (eligible_scores > 1)
    ).any():
        raise ValueError(
            "Fraud scores must be between 0 and 1."
        )

    return df


# =========================================================
# 3. EARLY DETECTION EVALUATION
# =========================================================

def evaluate_early_detection(
    predictions,
    threshold=DEFAULT_THRESHOLD,
    windows_hours=DEFAULT_WINDOWS,
):
    """
    Evaluate cumulative threshold-based detection.

    REQUIRED COLUMNS
    ----------------
    run_id
    sim_id
    first_activity (or first_activity_time)
    run_end (or run_end_time)
    window_hours
    is_fraud (or y_true)
    y_score

    OPTIONAL COLUMNS
    ----------------
    model_name
    split
    observed_hours
    is_window_complete

    Keep every represented SIM in the input table,
    including SIMs with incomplete observation windows.

    Scores may be missing for incomplete windows.

    Predictions at different checkpoints must come
    from the corresponding observation-window models.

    METRICS
    -------
    Detection rate:
        Eligible fraud SIMs flagged by checkpoint
        / All eligible fraud SIMs

    False positive rate:
        Eligible normal SIMs flagged by checkpoint
        / All eligible normal SIMs

    RETURNS
    -------
    per_sim:
        One row per SIM, model and simulation run.

    summary:
        Detection and false-positive rates per checkpoint.
    """

    if (
        not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    windows = sorted(set(windows_hours))

    if not windows or any(
        h not in DEFAULT_WINDOWS
        for h in windows
    ):
        raise ValueError(
            "Strict early detection supports 1h and 6h."
        )

    df = _prepare_predictions(
        predictions,
        windows,
    )

    metadata_columns = [
        "y_true",
        "first_activity_time",
        "run_end_time",
    ]

    # Labels and timestamps must remain consistent
    # for the same SIM across observation checkpoints.
    consistency = (
        df.groupby(SIM_KEYS)[metadata_columns]
        .nunique()
    )

    if (consistency > 1).any().any():
        raise ValueError(
            "Inconsistent SIM labels or observation timestamps."
        )

    # One row per represented SIM.
    #
    # This includes SIMs without any eligible checkpoint.
    per_sim = (
        df[SIM_KEYS + metadata_columns]
        .drop_duplicates(subset=SIM_KEYS)
        .set_index(SIM_KEYS)
    )

    # Convert the long prediction table into
    # one score column per checkpoint.
    scores = df.pivot(
        index=SIM_KEYS,
        columns="window_hours",
        values="y_score",
    )

    scores = scores.reindex(
        index=per_sim.index,
        columns=windows,
    )

    available_time = (
        per_sim["run_end_time"]
        - per_sim["first_activity_time"]
    )

    # Track the earliest valid flag.
    first_flag = np.full(
        len(per_sim),
        np.nan,
        dtype=float,
    )

    # A previous flag continues to count.
    cumulative_flag = np.zeros(
        len(per_sim),
        dtype=bool,
    )

    for hours in windows:

        eligible = (
            available_time
            >= pd.Timedelta(hours=hours)
        ).to_numpy()

        window_scores = scores[
            hours
        ].to_numpy(dtype=float)

        # Missing predictions for eligible SIMs
        # are errors, not normal classifications.
        if (
            eligible
            & ~np.isfinite(window_scores)
        ).any():
            raise ValueError(
                f"Missing {hours}h predictions "
                "for eligible SIMs."
            )

        flagged_now = (
            eligible
            & (window_scores >= threshold)
        )

        first_detection = (
            flagged_now
            & np.isnan(first_flag)
        )

        first_flag[first_detection] = hours

        cumulative_flag |= flagged_now

        per_sim[f"eligible_{hours}h"] = eligible

        per_sim[f"flagged_at_{hours}h"] = (
            pd.array(
                flagged_now,
                dtype="boolean",
            )
        )

        per_sim[f"flagged_by_{hours}h"] = (
            pd.array(
                cumulative_flag.copy(),
                dtype="boolean",
            )
        )

        # Incomplete windows have unknown status
        # for strict checkpoint evaluation.
        per_sim.loc[
            ~eligible,
            f"flagged_at_{hours}h",
        ] = pd.NA

        per_sim.loc[
            ~eligible,
            f"flagged_by_{hours}h",
        ] = pd.NA

    per_sim["first_flag_hours"] = first_flag

    per_sim = per_sim.reset_index()

    # =====================================================
    # 4. SUMMARY METRICS
    # =====================================================

    summary_rows = []

    for model_name, model_data in per_sim.groupby(
        "model_name"
    ):

        for hours in windows:

            eligible_col = f"eligible_{hours}h"
            flagged_col = f"flagged_by_{hours}h"

            eligible_data = model_data[
                model_data[eligible_col]
            ]

            fraud = eligible_data[
                eligible_data["y_true"] == 1
            ]

            normal = eligible_data[
                eligible_data["y_true"] == 0
            ]

            fraud_detected = int(
                fraud[flagged_col].sum()
            )

            normal_flagged = int(
                normal[flagged_col].sum()
            )

            total_fraud = len(fraud)
            total_normal = len(normal)

            detection_rate = (
                fraud_detected / total_fraud
                if total_fraud > 0
                else np.nan
            )

            false_positive_rate = (
                normal_flagged / total_normal
                if total_normal > 0
                else np.nan
            )

            censored_fraud = int(
                (
                    (model_data["y_true"] == 1)
                    & ~model_data[eligible_col]
                ).sum()
            )

            censored_normal = int(
                (
                    (model_data["y_true"] == 0)
                    & ~model_data[eligible_col]
                ).sum()
            )

            summary_rows.append({
                "model_name": model_name,
                "window_hours": hours,
                "threshold": threshold,

                "represented_fraud_sims": (
                    total_fraud + censored_fraud
                ),

                "eligible_fraud_sims": total_fraud,

                "fraud_detected": fraud_detected,

                "detection_rate": detection_rate,

                "censored_fraud_sims": censored_fraud,

                "eligible_normal_sims": total_normal,

                "normal_falsely_flagged": normal_flagged,

                "false_positive_rate": false_positive_rate,

                "censored_normal_sims": censored_normal,
            })

    summary = pd.DataFrame(summary_rows)

    return per_sim, summary


# =========================================================
# 5. FICTIONAL DEMONSTRATION
# =========================================================

if __name__ == "__main__":

    print("Testing Voyager early detection...\n")

    example = pd.DataFrame({
        "model_name": ["Demo"] * 8,

        "run_id": ["Run_A"] * 8,

        "sim_id": [
            "SIM_A", "SIM_A",
            "SIM_B", "SIM_B",
            "SIM_C", "SIM_C",
            "SIM_D", "SIM_D",
        ],

        "window_hours": [
            1, 6,
            1, 6,
            1, 6,
            1, 6,
        ],

        "first_activity": [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",

            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",

            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",

            "2026-01-01T22:00:00Z",
            "2026-01-01T22:00:00Z",
        ],

        "run_end": [
            "2026-01-02T00:00:00Z"
        ] * 8,

        "is_fraud": [
            1, 1,
            1, 1,
            1, 1,
            1, 1,
        ],

        "y_score": [
            0.20, 0.85,
            0.90, 0.30,
            0.10, 0.25,
            0.15, np.nan,
        ],

        "observed_hours": [
            1, 6,
            1, 6,
            1, 6,
            1, 2,
        ],

        "is_window_complete": [
            True, True,
            True, True,
            True, True,
            True, False,
        ],
    })

    per_sim, summary = evaluate_early_detection(
        example
    )

    print("SIM-level detection:")

    print(
        per_sim[[
            "sim_id",
            "y_true",
            "first_flag_hours",
            "eligible_1h",
            "eligible_6h",
            "flagged_by_1h",
            "flagged_by_6h",
        ]].to_string(index=False)
    )

    print("\nEarly detection summary:")

    print(
        summary.to_string(index=False)
    )
