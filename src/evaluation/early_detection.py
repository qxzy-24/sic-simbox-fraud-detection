
"""
Voyager - SIM-Box Fraud Detection
Early Detection Evaluation Module

Role 5: Evaluation & XAI Specialist

PURPOSE:
Measure how early the model flags fraudulent SIMs.

IMPORTANT ASSUMPTION:
The clock starts at each SIM's FIRST recorded outgoing call,
not at the beginning of the simulation.

We evaluate the model at:
    1 hour
    6 hours
    24 hours

A SIM is counted as "detected by 6h" if it was flagged
at either the 1-hour or the 6-hour checkpoint.

IMPORTANT:
These are detection CHECKPOINTS. If the first flag is
at 6h, we know detection happened by that checkpoint,
not necessarily at the exact moment 6 hours elapsed.

A SIM is only eligible for a window if the simulation
contains enough observation time after its first call.

For example:
- First activity: 20:00
- Simulation ends: 23:00
- Available observation: 3 hours

This SIM is eligible for the 1h evaluation,
but NOT the 6h or 24h evaluation.

NOTE:
The model must only use calls available up to each
checkpoint. This module evaluates predictions;
it does NOT build leak-free model features.
"""

import numpy as np
import pandas as pd


# Matches configs/config.yaml
DEFAULT_WINDOWS = (1, 6, 24)
DEFAULT_THRESHOLD = 0.5


# =========================================================
# 1. FIND EACH SIM'S FIRST ACTIVITY
# =========================================================

def get_first_activity(calls):
    """
    Find the first recorded outgoing call of each SIM.

    Expected columns in calls:
        run_id
        caller_id
        timestamp

    Returns columns:
        run_id
        sim_id
        first_activity_time

    Example:
        SIM_A called at 08:00, 09:00, 11:00.

        first_activity_time = 08:00

    The SIM's 6-hour checkpoint is therefore 14:00.

    NOTE:
    We use outgoing calls (caller_id) as the definition
    of SIM activity. This must be agreed with Lina.
    """

    required = ["run_id", "caller_id", "timestamp"]

    missing = [
        col for col in required
        if col not in calls.columns
    ]

    if missing:
        raise ValueError(
            f"Missing call columns: {missing}"
        )

    df = calls[required].copy()

    if df.isna().any().any():
        raise ValueError(
            "Call records contain missing required values."
        )

    # Convert timestamps into UTC datetime values.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce",
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Some call timestamps are invalid."
        )

    # Find the earliest outgoing call per SIM and run.
    first_activity = (
        df.groupby(["run_id", "caller_id"], as_index=False)
        ["timestamp"]
        .min()
    )

    first_activity = first_activity.rename(
        columns={
            "caller_id": "sim_id",
            "timestamp": "first_activity_time",
        }
    )

    return first_activity


# =========================================================
# 2. EARLY DETECTION EVALUATION
# =========================================================

def evaluate_early_detection(
    predictions,
    threshold=DEFAULT_THRESHOLD,
    windows_hours=DEFAULT_WINDOWS,
):
    """
    Evaluate early fraud detection at 1h, 6h and 24h.

    -------------------------------------------------------
    REQUIRED PREDICTION COLUMNS
    -------------------------------------------------------

    run_id:
        Simulation run identifier.

    sim_id:
        SIM being evaluated.

    first_activity_time:
        Timestamp of the SIM's first outgoing call.

    run_end_time:
        Timestamp when observation of the simulation ends.
        NOT the SIM's last call timestamp.

    window_hours:
        Observation checkpoint (1, 6 or 24).

    y_true:
        Actual SIM label.
        1 = Fraud
        0 = Normal

    y_score:
        Fraud score from the model, between 0 and 1.

    OPTIONAL:
        model_name
        If missing, "Model" is used.

    -------------------------------------------------------
    METRIC: DETECTION RATE BY TIME T
    -------------------------------------------------------

    Meaning:
    Of the fraudulent SIMs eligible for evaluation at
    time T, how many were flagged at least once by T?

    Equation:

        DetectionRate@T = D_T / F_T

    Symbols:

        T   = Time checkpoint (1h, 6h or 24h).

        D_T = Number of eligible fraudulent SIMs
              flagged at least once by time T.

        F_T = Total actual fraudulent SIMs eligible
              for evaluation at time T.

    Example:

        100 fraudulent SIMs have 6h of observation.
        85 were flagged at either 1h or 6h.

        DetectionRate@6h = 85 / 100 = 85%

    Our project's target:
        At least 80% detected within 6 hours.

    IMPORTANT:
    This measures threshold-based detection at the
    available checkpoints, NOT daily Precision@10.

    -------------------------------------------------------
    METRIC: FALSE POSITIVE RATE BY TIME T
    -------------------------------------------------------

    Meaning:
    Of eligible NORMAL SIMs, how many were incorrectly
    flagged at least once by time T?

    Equation:

        FPR@T = FP_T / N_T

    Symbols:

        FP_T = Normal SIMs falsely flagged by time T.
        N_T  = Total normal SIMs eligible at time T.

    Lower is better.

    -------------------------------------------------------
    RETURNS
    -------------------------------------------------------

    per_sim:
        One row per SIM, per model, per simulation run.

    summary:
        Detection and false-positive rates by model
        and time window.
    """

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    windows = sorted(set(windows_hours))

    if not windows or any(
        not isinstance(h, (int, np.integer)) or h <= 0
        for h in windows
    ):
        raise ValueError(
            "Observation windows must be positive integers."
        )

    required = [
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
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    if predictions.empty:
        raise ValueError(
            "Prediction table is empty."
        )

    df = predictions.copy()

    if "model_name" not in df.columns:
        df["model_name"] = "Model"

    if df[required + ["model_name"]].isna().any().any():
        raise ValueError(
            "Prediction table contains missing required values."
        )

    # Convert labels, scores and window hours to numbers.
    for col in ["y_true", "y_score", "window_hours"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    if df[["y_true", "y_score", "window_hours"]].isna().any().any():
        raise ValueError(
            "Invalid labels, scores or window hours."
        )

    if not df["y_true"].isin([0, 1]).all():
        raise ValueError(
            "Actual labels must be 0 or 1."
        )

    if not np.isfinite(df["y_score"]).all():
        raise ValueError(
            "Scores must be finite numbers."
        )

    if not df["y_score"].between(0, 1).all():
        raise ValueError(
            "Fraud scores must be between 0 and 1."
        )

    if not df["window_hours"].isin(windows).all():
        raise ValueError(
            f"Window hours must be among {windows}."
        )

    df["y_true"] = df["y_true"].astype(int)
    df["window_hours"] = df["window_hours"].astype(int)

    # Convert time columns into timestamps.
    for col in ["first_activity_time", "run_end_time"]:
        df[col] = pd.to_datetime(
            df[col],
            utc=True,
            errors="coerce",
        )

    if df[["first_activity_time", "run_end_time"]].isna().any().any():
        raise ValueError(
            "Invalid first-activity or run-end timestamps."
        )

    # A SIM cannot have two predictions for the same
    # model, simulation run and checkpoint.
    key_columns = [
        "model_name",
        "run_id",
        "sim_id",
        "window_hours",
    ]

    if df.duplicated(subset=key_columns).any():
        raise ValueError(
            "Duplicate predictions for a SIM/checkpoint."
        )

    per_sim_rows = []

    # Treat SIM IDs from separate runs as different cases.
    groups = df.groupby(
        ["model_name", "run_id", "sim_id"]
    )

    for (model_name, run_id, sim_id), group in groups:

        # A SIM must have one consistent true label
        # and observation period across checkpoints.
        for col in [
            "y_true",
            "first_activity_time",
            "run_end_time",
        ]:
            if group[col].nunique() != 1:
                raise ValueError(
                    f"Inconsistent {col} for "
                    f"run={run_id}, sim={sim_id}"
                )

        actual_label = int(group["y_true"].iloc[0])
        first_time = group["first_activity_time"].iloc[0]
        run_end = group["run_end_time"].iloc[0]

        if run_end <= first_time:
            raise ValueError(
                f"Run ends before/at first activity: {sim_id}"
            )

        # Create a dictionary:
        #
        # {1: 0.20, 6: 0.75, 24: 0.90}
        #
        # Key = checkpoint in hours
        # Value = predicted fraud score
        scores = dict(
            zip(group["window_hours"], group["y_score"])
        )

        eligible = {}

        for hours in windows:

            # End of this SIM's observation window:
            #
            # cutoff = first activity + number of hours
            cutoff = first_time + pd.Timedelta(hours=hours)

            # A full window is available only if the
            # simulation continued until the cutoff.
            eligible[hours] = cutoff <= run_end

            has_prediction = hours in scores

            # Do not silently interpret a missing
            # prediction as a normal classification.
            if eligible[hours] and not has_prediction:
                raise ValueError(
                    f"Missing {hours}h prediction for "
                    f"run={run_id}, sim={sim_id}. "
                    "The full observation window exists."
                )

            # Reject scores for windows that extend beyond
            # the end of the simulation.
            if not eligible[hours] and has_prediction:
                raise ValueError(
                    f"{hours}h prediction is not observable "
                    f"for run={run_id}, sim={sim_id}."
                )

        # Find the FIRST checkpoint where score >= threshold.
        #
        # Example:
        # 1h  = 0.20 -> No flag
        # 6h  = 0.75 -> Flag
        # 24h = 0.90 -> Flag
        #
        # First flag = 6 hours
        first_flag = next(
            (
                hours
                for hours in windows
                if eligible[hours]
                and scores[hours] >= threshold
            ),
            None,
        )

        result = {
            "model_name": model_name,
            "run_id": run_id,
            "sim_id": sim_id,
            "y_true": actual_label,
            "first_activity_time": first_time,
            "run_end_time": run_end,
            "first_flag_hours": (
                first_flag if first_flag is not None
                else np.nan
            ),
        }

        for hours in windows:

            # Eligibility: has enough observation time?
            result[f"eligible_{hours}h"] = eligible[hours]

            # Cumulative alert status:
            #
            # If first flagged at 1h, then:
            # flagged_by_1h  = True
            # flagged_by_6h  = True
            # flagged_by_24h = True
            #
            # A previous alert still counts even if a
            # later fraud score falls below the threshold.
            #
            # pd.NA means this window was not observable,
            # NOT that the model predicted normal.
            if eligible[hours]:
                result[f"flagged_by_{hours}h"] = (
                    first_flag is not None
                    and first_flag <= hours
                )
            else:
                result[f"flagged_by_{hours}h"] = pd.NA

        per_sim_rows.append(result)

    per_sim = pd.DataFrame(per_sim_rows)

    # =====================================================
    # 3. SUMMARY FOR EACH MODEL AND OBSERVATION WINDOW
    # =====================================================

    summary_rows = []

    for model_name, model_data in per_sim.groupby("model_name"):

        for hours in windows:

            eligible_col = f"eligible_{hours}h"
            flagged_col = f"flagged_by_{hours}h"

            # Only SIMs with a complete observation
            # window can contribute to this result.
            eligible_data = model_data[
                model_data[eligible_col]
            ]

            # Actual fraud SIMs eligible for this window
            fraud = eligible_data[
                eligible_data["y_true"] == 1
            ]

            # Actual normal SIMs eligible for this window
            normal = eligible_data[
                eligible_data["y_true"] == 0
            ]

            # Number of fraudulent SIMs flagged by time T
            fraud_detected = int(
                fraud[flagged_col].sum()
            )

            # Number of normal SIMs falsely flagged by T
            normal_flagged = int(
                normal[flagged_col].sum()
            )

            total_fraud = len(fraud)
            total_normal = len(normal)

            # DetectionRate@T = detected fraud / eligible fraud
            detection_rate = (
                fraud_detected / total_fraud
                if total_fraud > 0
                else np.nan
            )

            # FPR@T = falsely flagged normal / eligible normal
            false_positive_rate = (
                normal_flagged / total_normal
                if total_normal > 0
                else np.nan
            )

            # Fraud SIMs for which this complete
            # observation window was unavailable
            censored_fraud = int(
                (
                    (model_data["y_true"] == 1)
                    & (~model_data[eligible_col])
                ).sum()
            )

            summary_rows.append({
                "model_name": model_name,
                "window_hours": hours,
                "eligible_fraud_sims": total_fraud,
                "fraud_detected": fraud_detected,
                "detection_rate": detection_rate,
                "eligible_normal_sims": total_normal,
                "normal_falsely_flagged": normal_flagged,
                "false_positive_rate": false_positive_rate,
                "censored_fraud_sims": censored_fraud,
            })

    summary = pd.DataFrame(summary_rows)

    return per_sim, summary


# =========================================================
# 4. TEST WITH FICTIONAL DATA
# =========================================================

if __name__ == "__main__":

    print("Testing Voyager early detection...\n")

    # All simulations below end at midnight, Jan 2.
    #
    # SIM_A: fraud, first flagged at 6h.
    # SIM_B: fraud, first flagged at 1h.
    # SIM_C: fraud, starts late, only 1h available.
    # SIM_D: normal, falsely flagged at 6h.

    example = pd.DataFrame(
        [
            # SIM_A: full 24h available
            ["Demo", "Run_A", "SIM_A",
             "2026-01-01T00:00:00Z",
             "2026-01-02T00:00:00Z", 1, 1, 0.20],

            ["Demo", "Run_A", "SIM_A",
             "2026-01-01T00:00:00Z",
             "2026-01-02T00:00:00Z", 6, 1, 0.81],

            ["Demo", "Run_A", "SIM_A",
             "2026-01-01T00:00:00Z",
             "2026-01-02T00:00:00Z", 24, 1, 0.90],

            # SIM_B: starts at 01:00, so 24h unavailable
            ["Demo", "Run_A", "SIM_B",
             "2026-01-01T01:00:00Z",
             "2026-01-02T00:00:00Z", 1, 1, 0.85],

            ["Demo", "Run_A", "SIM_B",
             "2026-01-01T01:00:00Z",
             "2026-01-02T00:00:00Z", 6, 1, 0.78],

            # SIM_C: starts at 22:00, so only 1h available
            ["Demo", "Run_A", "SIM_C",
             "2026-01-01T22:00:00Z",
             "2026-01-02T00:00:00Z", 1, 1, 0.10],

            # SIM_D: normal SIM, full 24h available
            ["Demo", "Run_A", "SIM_D",
             "2026-01-01T00:00:00Z",
             "2026-01-02T00:00:00Z", 1, 0, 0.10],

            ["Demo", "Run_A", "SIM_D",
             "2026-01-01T00:00:00Z",
             "2026-01-02T00:00:00Z", 6, 0, 0.70],

            ["Demo", "Run_A", "SIM_D",
             "2026-01-01T00:00:00Z",
             "2026-01-02T00:00:00Z", 24, 0, 0.20],
        ],
        columns=[
            "model_name",
            "run_id",
            "sim_id",
            "first_activity_time",
            "run_end_time",
            "window_hours",
            "y_true",
            "y_score",
        ],
    )

    per_sim, summary = evaluate_early_detection(
        example,
        threshold=0.5,
    )

    print("First flag for each SIM:")
    print(
        per_sim[
            ["sim_id", "y_true", "first_flag_hours"]
        ].to_string(index=False)
    )

    print("\nEarly detection summary:")
    print(summary.to_string(index=False))
