"""
Evaluation Metrics Module

Calculates:
- Precision
- Recall
- F1-score
- PR-AUC (Average Precision)
- ROC-AUC
- Confusion matrix
- False Positive Rate
- Precision at daily alert budget (default: 10)
- Recall at daily alert budget

IMPORTANT:
Evaluate only on the correct validation or test split.
Do not mix different observation windows when scoring.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)


# Matches configs/config.yaml
DEFAULT_ALERT_BUDGET = 10
DEFAULT_THRESHOLD = 0.5


def _validate_inputs(y_true, y_score):
    """
    Check labels and predicted fraud scores.

    y_true: actual labels (0 = normal, 1 = fraud)
    y_score: predicted fraud scores between 0 and 1
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("Inputs must be 1D arrays.")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if len(y_true) != len(y_score):
        raise ValueError(
            "y_true and y_score must have the same length."
        )

    if not np.all(np.isfinite(y_true)):
        raise ValueError("y_true contains missing/invalid values.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("Labels must be 0 or 1.")

    if not np.all(np.isfinite(y_score)):
        raise ValueError("Scores contain missing/invalid values.")

    if np.any((y_score < 0) | (y_score > 1)):
        raise ValueError(
            "Fraud scores must be between 0 and 1."
        )

    return y_true.astype(int), y_score


def evaluate_model(
    y_true,
    y_score,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Calculate classification metrics for a single model
    and a single observation window.

    Parameters
    ----------
    y_true : array-like
        Real fraud labels (0 or 1).

    y_score : array-like
        Model fraud scores between 0 and 1.

    threshold : float
        Scores >= threshold are classified as fraud.

    Returns
    -------
    dict
        Classification metrics and confusion matrix counts.
    """

    y_true, y_score = _validate_inputs(y_true, y_score)

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    # Convert fraud scores to predicted classes
    y_pred = (y_score >= threshold).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Avoid division by zero
    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0 else np.nan
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0 else np.nan
    )

    # Ranking metrics require both classes
    has_both_classes = len(np.unique(y_true)) == 2

    if has_both_classes:
        pr_auc = average_precision_score(
            y_true, y_score
        )
        roc_auc = roc_auc_score(
            y_true, y_score
        )
    else:
        pr_auc = np.nan
        roc_auc = np.nan

    results = {
        "n_examples": len(y_true),
        "n_fraud": int(np.sum(y_true == 1)),
        "n_normal": int(np.sum(y_true == 0)),

        "threshold": threshold,

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        # PR-AUC reported using Average Precision
        "pr_auc": pr_auc,

        "roc_auc": roc_auc,

        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,

        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }

    return results


def precision_at_k(y_true, y_score, k=10):
    """
    Calculate precision among the top K highest-risk SIMs.

    If fewer than K candidates are available, precision
    is calculated among the available candidates.

    Ties are resolved by input order. For reproducible
    comparisons, provide a consistent SIM ordering.
    """

    y_true, y_score = _validate_inputs(y_true, y_score)

    if k < 1 or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a positive integer.")

    # Sort from highest to lowest risk score
    top_indices = np.argsort(
        -y_score, kind="stable"
    )[:k]

    top_labels = y_true[top_indices]

    return float(np.mean(top_labels))


def evaluate_daily_alerts(
    predictions,
    k=DEFAULT_ALERT_BUDGET,
):
    """
    Evaluate the top K alerts separately for each
    simulation run and simulated observation day.

    Expected DataFrame columns:
        run_id
        observation_day
        sim_id
        y_true
        y_score

    One row should represent one candidate SIM
    at one scoring checkpoint.

    Returns
    -------
    pd.DataFrame
        One row of results per run/day.
    """

    required = [
        "run_id",
        "observation_day",
        "sim_id",
        "y_true",
        "y_score",
    ]

    missing = [
        col for col in required
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer.")

    if predictions.empty:
        raise ValueError("Prediction table is empty.")

    if predictions[required].isna().any().any():
        raise ValueError(
            "Required prediction columns contain missing values."
        )

    if predictions.duplicated(
        subset=["run_id", "observation_day", "sim_id"]
    ).any():
        raise ValueError(
            "Duplicate SIM predictions in the same run/day. "
            "Filter to one model and one observation window."
        )

    _validate_inputs(
        predictions["y_true"],
        predictions["y_score"],
    )

    daily_results = []

    for (run_id, day), group in predictions.groupby(
        ["run_id", "observation_day"]
    ):
        # Stable tie-breaking by SIM identifier
        ranked = group.assign(
            _sim_sort=group["sim_id"].astype(str)
        ).sort_values(
            ["y_score", "_sim_sort"],
            ascending=[False, True],
        )

        top_alerts = ranked.head(k)

        total_fraud = int(group["y_true"].sum())
        alerts_count = len(top_alerts)

        correct_alerts = int(top_alerts["y_true"].sum())
        false_alerts = alerts_count - correct_alerts

        precision = correct_alerts / alerts_count

        recall = (
            correct_alerts / total_fraud
            if total_fraud > 0 else np.nan
        )

        daily_results.append({
            "run_id": run_id,
            "observation_day": day,
            "available_sims": len(group),
            "fraud_sims": total_fraud,
            "alert_budget": k,
            "alerts_generated": alerts_count,
            "correct_alerts": correct_alerts,
            "false_alerts": false_alerts,
            "precision_at_budget": precision,
            "recall_at_budget": recall,
        })

    return pd.DataFrame(daily_results)


def evaluate_predictions(
    predictions,
    threshold=DEFAULT_THRESHOLD,
    daily_alert_budget=DEFAULT_ALERT_BUDGET,
):
    """
    Evaluate multiple models and observation windows.

    Expected columns:
        model_name
        window_hours
        run_id
        observation_day
        sim_id
        y_true
        y_score

    IMPORTANT:
    Pass predictions from only ONE data partition
    at a time (validation OR test).

    Returns
    -------
    summary : pd.DataFrame
        One row per model and observation window.

    daily_details : pd.DataFrame
        Daily top-K results by model and window.
    """

    required = [
        "model_name",
        "window_hours",
        "run_id",
        "observation_day",
        "sim_id",
        "y_true",
        "y_score",
    ]

    missing = [
        col for col in required
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if predictions.empty:
        raise ValueError("Prediction table is empty.")

    if predictions[required].isna().any().any():
        raise ValueError(
            "Prediction table contains missing required values."
        )

    # Check all scores and labels before evaluating
    _validate_inputs(
        predictions["y_true"],
        predictions["y_score"],
    )

    summary_rows = []
    daily_tables = []

    # Evaluate each model and observation window separately
    grouped = predictions.groupby(
        ["model_name", "window_hours"]
    )

    for (model_name, window_hours), group in grouped:

        # Standard classification metrics
        metrics = evaluate_model(
            group["y_true"],
            group["y_score"],
            threshold=threshold,
        )

        # Top-K alerts per simulation day
        daily = evaluate_daily_alerts(
            group,
            k=daily_alert_budget,
        )

        daily["model_name"] = model_name
        daily["window_hours"] = window_hours

        daily_tables.append(daily)

        # Aggregate operational alert metrics
        total_alerts = int(daily["alerts_generated"].sum())
        correct_alerts = int(daily["correct_alerts"].sum())
        false_alerts = int(daily["false_alerts"].sum())

        precision_at_budget = (
            correct_alerts / total_alerts
            if total_alerts > 0 else np.nan
        )

        total_fraud_observations = int(
            daily["fraud_sims"].sum()
        )

        recall_at_budget = (
            correct_alerts / total_fraud_observations
            if total_fraud_observations > 0 else np.nan
        )

        metrics.update({
            "model_name": model_name,
            "window_hours": window_hours,
            "daily_alert_budget": daily_alert_budget,
            "simulation_days": len(daily),
            "alerts_generated": total_alerts,
            "correct_alerts_at_budget": correct_alerts,
            "false_alerts_at_budget": false_alerts,
            "precision_at_budget": precision_at_budget,
            "recall_at_budget": recall_at_budget,
            "mean_daily_precision": float(
                daily["precision_at_budget"].mean()
            ),
        })

        summary_rows.append(metrics)

    summary = pd.DataFrame(summary_rows)

    daily_details = pd.concat(
        daily_tables,
        ignore_index=True,
    )

    return summary, daily_details


# ---------------------------------------------------
# Small example to test the module independently
# ---------------------------------------------------

if __name__ == "__main__":

    print("Testing Voyager evaluation metrics...\n")

    # Fictional labels and model scores
    y_true = [1, 0, 1, 0, 0]
    y_score = [0.95, 0.10, 0.85, 0.72, 0.05]

    results = evaluate_model(y_true, y_score)

    print("Classification metrics:")
    for name, value in results.items():
        print(f"{name}: {value}")

    print("\nPrecision@2:")
    print(precision_at_k(y_true, y_score, k=2))

    # Fictional prediction table
    example = pd.DataFrame({
        "model_name": ["XGBoost"] * 5,
        "window_hours": [24] * 5,
        "run_id": ["simulation_A"] * 5,
        "observation_day": ["2021-03-17"] * 5,
        "sim_id": [
            "SIM_1", "SIM_2", "SIM_3",
            "SIM_4", "SIM_5"
        ],
        "y_true": y_true,
        "y_score": y_score,
    })

    summary, daily = evaluate_predictions(
        example,
    )

    print("\nModel summary:")
    print(summary.to_string(index=False))

    print("\nDaily alert results:")
    print(daily.to_string(index=False))
