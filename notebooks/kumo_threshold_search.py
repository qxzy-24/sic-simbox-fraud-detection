from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_model
from src.models.pipeline import evaluate_with_shared_metrics

INPUT = ROOT / "reports" / "kumo_final_fit" / "kumo_validation_predictions.csv"
OUTPUT_DIR = ROOT / "reports" / "kumo_threshold_search"

WINDOWS = (1, 6, 24)

# Comparator targets, interpreted as false-positive rates.
ALL_FPR_CAP = 0.004
UNSEEN_FPR_CAP = 0.0105

THRESHOLD_DEFAULT = 0.5
ALERT_BUDGET = 10


def cohort_counts(frame: pd.DataFrame, thresholds: np.ndarray):
    y = frame["is_fraud"].to_numpy(dtype=int)
    scores = frame["y_score"].to_numpy(dtype=float)

    positive_scores = np.sort(scores[y == 1])
    negative_scores = np.sort(scores[y == 0])

    tp = len(positive_scores) - np.searchsorted(
        positive_scores, thresholds, side="left"
    )
    fp = len(negative_scores) - np.searchsorted(
        negative_scores, thresholds, side="left"
    )

    fn = len(positive_scores) - tp
    tn = len(negative_scores) - fp

    recall = tp / len(positive_scores)
    fpr = fp / len(negative_scores)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(recall, dtype=float),
        where=(tp + fp) > 0,
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
    }


def choose_threshold(all_frame, unseen_frame):
    # Candidate thresholds are all distinct observed validation scores.
    thresholds = np.sort(
        all_frame["y_score"].to_numpy(dtype=float)
    )[::-1]
    thresholds = np.unique(thresholds)[::-1]

    all_stats = cohort_counts(all_frame, thresholds)
    unseen_stats = cohort_counts(unseen_frame, thresholds)

    eligible = (
        (all_stats["fpr"] <= ALL_FPR_CAP)
        & (unseen_stats["fpr"] <= UNSEEN_FPR_CAP)
    )

    indices = np.flatnonzero(eligible)

    if len(indices) == 0:
        raise RuntimeError(
            "No threshold satisfies both All and Unseen FPR constraints."
        )

    # Maximize Unseen Recall. Ties: maximize All Recall,
    # then minimize All FPR, then choose the higher threshold.
    best_recall = unseen_stats["recall"][indices].max()
    candidates = indices[
        np.isclose(
            unseen_stats["recall"][indices],
            best_recall,
        )
    ]

    best_all_recall = all_stats["recall"][candidates].max()
    candidates = candidates[
        np.isclose(
            all_stats["recall"][candidates],
            best_all_recall,
        )
    ]

    best_all_fpr = all_stats["fpr"][candidates].min()
    candidates = candidates[
        np.isclose(
            all_stats["fpr"][candidates],
            best_all_fpr,
        )
    ]

    best_index = candidates[
        np.argmax(thresholds[candidates])
    ]

    return (
        float(thresholds[best_index]),
        all_stats,
        unseen_stats,
        int(best_index),
        int(len(indices)),
    )


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT}"
        )

    df = pd.read_csv(INPUT)

    required = {
        "run_id",
        "sim_id",
        "window_hours",
        "is_fraud",
        "seen_in_train",
        "model_name",
        "y_score",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.copy()
    df["window_hours"] = pd.to_numeric(
        df["window_hours"], errors="raise"
    ).astype(int)
    df["is_fraud"] = pd.to_numeric(
        df["is_fraud"], errors="raise"
    ).astype(int)
    df["y_score"] = pd.to_numeric(
        df["y_score"], errors="raise"
    ).astype(float)
    df["seen_in_train"] = df["seen_in_train"].astype(bool)
    df["run_id"] = df["run_id"].astype(str)
    df["sim_id"] = df["sim_id"].astype(str)

    if not np.isfinite(df["y_score"]).all():
        raise ValueError("Prediction scores contain NaN or infinity.")

    if not df["y_score"].between(0, 1).all():
        raise ValueError("Prediction scores must be in [0, 1].")

    if not df["is_fraud"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1.")

    if df.duplicated(
        ["run_id", "sim_id", "window_hours"]
    ).any():
        raise ValueError(
            "Duplicate run/SIM/window prediction rows were found."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    cohort_rows = []
    daily_rows = []
    thresholds_json = {}

    for window in WINDOWS:
        all_df = df.loc[df["window_hours"] == window].copy()
        unseen_df = all_df.loc[
            ~all_df["seen_in_train"]
        ].copy()

        if all_df.empty or unseen_df.empty:
            raise ValueError(
                f"Missing All or Unseen rows for {window}h."
            )

        if all_df["is_fraud"].nunique() != 2:
            raise ValueError(f"All cohort lacks both classes at {window}h.")

        if unseen_df["is_fraud"].nunique() != 2:
            raise ValueError(f"Unseen cohort lacks both classes at {window}h.")

        threshold, all_stats, unseen_stats, idx, feasible_count = (
            choose_threshold(all_df, unseen_df)
        )

        all_metrics = evaluate_model(
            all_df["is_fraud"],
            all_df["y_score"],
            threshold=threshold,
        )
        unseen_metrics = evaluate_model(
            unseen_df["is_fraud"],
            unseen_df["y_score"],
            threshold=threshold,
        )

        # Operational Top-K metrics come from the team's shared evaluator.
        # The current prediction file has no observation_day column;
        # the shared pipeline defaults it to day 1 per simulation run.
        all_shared = evaluate_with_shared_metrics(
            all_df,
            all_df["y_score"].to_numpy(),
            model_name="Kumo-Tabular",
            daily_alert_budget=ALERT_BUDGET,
            threshold=threshold,
            default_window_hours=window,
        )

        unseen_shared = evaluate_with_shared_metrics(
            unseen_df,
            unseen_df["y_score"].to_numpy(),
            model_name="Kumo-Tabular",
            daily_alert_budget=ALERT_BUDGET,
            threshold=threshold,
            default_window_hours=window,
        )

        for cohort_name, frame, metrics, shared in (
            ("all", all_df, all_metrics, all_shared),
            ("unseen", unseen_df, unseen_metrics, unseen_shared),
        ):
            daily = shared["daily_details"].copy()
            daily["window_hours"] = window
            daily["cohort"] = cohort_name
            daily_rows.append(daily)

            cohort_rows.append({
                "window_hours": window,
                "cohort": cohort_name,
                "threshold": threshold,
                "rows": len(frame),
                "fraud": int(frame["is_fraud"].sum()),
                "normal": int((frame["is_fraud"] == 0).sum()),
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "false_positive_rate": metrics["false_positive_rate"],
                "true_positives": metrics["true_positives"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"],
                "true_negatives": metrics["true_negatives"],
                "precision_at_budget": shared["precision_at_budget"],
                "recall_at_budget": shared["recall_at_budget"],
                "mean_daily_precision": shared["mean_daily_precision"],
            })

        summary_rows.append({
            "window_hours": window,
            "threshold": threshold,
            "all_fpr_cap": ALL_FPR_CAP,
            "unseen_fpr_cap": UNSEEN_FPR_CAP,
            "all_fpr": all_metrics["false_positive_rate"],
            "unseen_fpr": unseen_metrics["false_positive_rate"],
            "all_recall": all_metrics["recall"],
            "unseen_recall": unseen_metrics["recall"],
            "all_precision": all_metrics["precision"],
            "unseen_precision": unseen_metrics["precision"],
            "all_pr_auc": all_metrics["pr_auc"],
            "unseen_pr_auc": unseen_metrics["pr_auc"],
            "all_topk_precision": all_shared["precision_at_budget"],
            "unseen_topk_precision": unseen_shared["precision_at_budget"],
            "feasible_threshold_count": feasible_count,
        })

        thresholds_json[str(window)] = threshold

        print(
            f"{window}h: threshold={threshold:.8f} | "
            f"All Recall={all_metrics['recall']:.4%}, "
            f"All FPR={all_metrics['false_positive_rate']:.4%} | "
            f"Unseen Recall={unseen_metrics['recall']:.4%}, "
            f"Unseen FPR={unseen_metrics['false_positive_rate']:.4%}"
        )

    summary = pd.DataFrame(summary_rows)
    cohorts = pd.DataFrame(cohort_rows)
    daily = pd.concat(daily_rows, ignore_index=True)

    summary.to_csv(
        OUTPUT_DIR / "kumo_threshold_summary.csv",
        index=False,
    )
    cohorts.to_csv(
        OUTPUT_DIR / "kumo_threshold_cohort_metrics.csv",
        index=False,
    )
    daily.to_csv(
        OUTPUT_DIR / "kumo_threshold_daily_details.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "kumo_thresholds.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "selection_basis": (
                    "Validation; maximize Unseen Recall subject to "
                    "All FPR <= 0.40% and Unseen FPR <= 1.05%"
                ),
                "thresholds_by_window": thresholds_json,
            },
            f,
            indent=2,
        )

    print("\nSaved threshold reports to:", OUTPUT_DIR)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
