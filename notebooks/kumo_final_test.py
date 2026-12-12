
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.kumo_tabular import KumoTabularClassifier
from src.models.pipeline import evaluate_with_shared_metrics
from src.evaluation.metrics import DEFAULT_ALERT_BUDGET


# =====================================================
# PATHS
# =====================================================

TEST_PATH = (
    ROOT / "data" / "processed_unseen"
    / "test_features.parquet"
)

CONTEXT_DIR = (
    ROOT / "models" / "checkpoints"
    / "kumo_contexts"
)

REPORT_DIR = (
    ROOT / "reports" / "kumo_final_test"
)

METADATA_PATH = CONTEXT_DIR / "metadata.json"


# =====================================================
# FROZEN CONFIGURATION
# Do not tune these values using Test.
# =====================================================

THRESHOLDS = {
    1: 0.94807060,
    6: 0.91483593,
    24: 0.72278440,
}

MODEL_SIZE = "small"
DEVICE = "cpu"
RANDOM_STATE = 44
BATCH_SIZE = 1024

WINDOWS = [1, 6, 24]


# =====================================================
# LOAD DATA AND METADATA
# =====================================================

def load_inputs():

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    test = pd.read_parquet(TEST_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    required = {
        "run_id",
        "sim_id",
        "window_hours",
        "is_fraud",
        "split",
        "is_window_complete",
        "seen_in_train",
    }

    missing = required - set(test.columns)

    if missing:
        raise ValueError(
            f"Test data missing columns: {sorted(missing)}"
        )

    if not (
        test["split"].astype(str).str.lower() == "test"
    ).all():
        raise ValueError(
            "Input contains rows outside the Test split."
        )

    if test["seen_in_train"].isna().any():
        raise ValueError("seen_in_train contains missing values.")

    if not test["seen_in_train"].isin([True, False]).all():
        raise ValueError("seen_in_train must be boolean.")

    test = test.copy()

    if "observation_day" not in test.columns:
      test["observation_day"] = 1
    else:
      test["observation_day"] = pd.to_numeric(
        test["observation_day"],
        errors="raise",
    ).astype(int)


    test["run_id"] = test["run_id"].astype(str).str.strip()
    test["sim_id"] = test["sim_id"].astype(str).str.strip()

    test["window_hours"] = pd.to_numeric(
        test["window_hours"],
        errors="raise",
    ).astype(int)

    test["is_fraud"] = pd.to_numeric(
        test["is_fraud"],
        errors="raise",
    ).astype(int)

    if not test["is_fraud"].isin([0, 1]).all():
        raise ValueError("Invalid fraud labels.")

    return test, metadata


# =====================================================
# PREPARE ONE OBSERVATION WINDOW
# =====================================================

def prepare_window(test, window):

    df = test.loc[
        test["window_hours"] == window
    ].copy()

    if window in (1, 6):

        df = df.loc[
            df["is_window_complete"].astype(bool)
        ].copy()

    if df.empty:
        raise ValueError(
            f"No eligible Test data for window {window}h."
        )

    if df["is_fraud"].nunique() != 2:
        raise ValueError(
            f"Test window {window}h must contain both classes."
        )

    return df


# =====================================================
# EVALUATION AND SAVING
# =====================================================

def evaluate_cohort(
    df,
    scores,
    window,
    cohort,
    threshold,
):

    result = evaluate_with_shared_metrics(
        df,
        scores,
        model_name="Kumo-Tabular",
        daily_alert_budget=DEFAULT_ALERT_BUDGET,
        threshold=threshold,
        default_window_hours=window,
    )

    summary = {
        key: value
        for key, value in result.items()
        if key != "daily_details"
    }

    summary.update({
        "cohort": cohort,
        "window_hours": window,
        "threshold": threshold,
    })

    daily = result["daily_details"].copy()
    daily["cohort"] = cohort
    daily["threshold"] = threshold

    return summary, daily


def save_results(
    summaries,
    daily_results,
    predictions,
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(summaries).to_csv(
        REPORT_DIR / "kumo_test_summary.csv",
        index=False,
    )

    if daily_results:

        pd.concat(
            daily_results,
            ignore_index=True,
        ).to_csv(
            REPORT_DIR / "kumo_test_daily_details.csv",
            index=False,
        )

    if predictions:

        pd.concat(
            predictions,
            ignore_index=True,
        ).to_csv(
            REPORT_DIR / "kumo_test_predictions.csv",
            index=False,
        )


# =====================================================
# MAIN FINAL TEST
# =====================================================

def main():

    started = time.perf_counter()

    test, metadata = load_inputs()

    features = metadata["feature_columns"]

    if metadata.get("model_size") != MODEL_SIZE:
        raise ValueError("Model size differs from saved metadata.")

    if metadata.get("device") != DEVICE:
        raise ValueError("Device differs from saved metadata.")

    print("=" * 70)
    print("KUMO FINAL TEST EVALUATION")
    print("=" * 70)

    print("Test rows:", len(test))
    print("Features:", len(features))
    print("Model size:", MODEL_SIZE)
    print("Device:", DEVICE)

    print("\nFrozen thresholds:")

    for window, threshold in THRESHOLDS.items():
        print(f"{window}h: {threshold:.8f}")

    summaries = []
    daily_results = []
    predictions = []

    for window in WINDOWS:

        print("\n" + "=" * 70)
        print(f"FINAL TEST WINDOW: {window}h")
        print("=" * 70)

        window_started = time.perf_counter()

        test_window = prepare_window(test, window)

        settings = metadata["windows"][str(window)]

        context_path = ROOT / settings["context_path"]

        if not context_path.exists():
            raise FileNotFoundError(context_path)

        context = pd.read_parquet(context_path)

        if len(context) != settings["context_size"]:
            raise ValueError(
                f"Saved Context size mismatch for {window}h."
            )

        if not context["split"].astype(str).str.lower().eq("train").all():
            raise ValueError(
                f"Non-training rows found in {window}h Context."
            )

        # Verify target balance.
        fraud_count = int(context["is_fraud"].sum())
        normal_count = int((context["is_fraud"] == 0).sum())

        if fraud_count != settings["context_fraud"]:
            raise ValueError("Context fraud count mismatch.")

        if normal_count != settings["context_normal"]:
            raise ValueError("Context normal count mismatch.")

        # Verify model features exist in both context and test.
        for feature in features:

            if feature not in context.columns:
                raise ValueError(
                    f"Context missing feature: {feature}"
                )

            if feature not in test_window.columns:
                raise ValueError(
                    f"Test missing feature: {feature}"
                )

        context_ids = set(
            context["sim_id"].astype(str).str.strip()
        )

        unseen_df = test_window.loc[
            test_window["seen_in_train"].eq(False)
        ].copy()

        unseen_ids = set(
            unseen_df["sim_id"].astype(str).str.strip()
        )

        overlap = context_ids.intersection(unseen_ids)

        if overlap:
            raise AssertionError(
                f"Unseen SIM overlap for {window}h: {len(overlap)}"
            )

        if unseen_df.empty:
            raise ValueError(
                f"No Unseen Test rows for {window}h."
            )

        if unseen_df["is_fraud"].nunique() != 2:
            raise ValueError(
                f"Unseen Test must contain both classes for {window}h."
            )

        print("Context:", len(context))
        print("Context SIM-Box:", fraud_count)
        print("Context Normal:", normal_count)
        print("Estimators:", settings["num_estimators"])

        print("\nTest All rows:", len(test_window))
        print(
            "Test Unseen rows:",
            len(unseen_df),
        )
        print(
            "Unseen SIM-Box:",
            int(unseen_df["is_fraud"].sum()),
        )
        print(
            "Unseen Normal:",
            int((unseen_df["is_fraud"] == 0).sum()),
        )

        print("Context/Test Unseen overlap:", len(overlap))

        model = KumoTabularClassifier(
            size=MODEL_SIZE,
            device=DEVICE,
            num_estimators=settings["num_estimators"],
            estimator_batch_size=1,
            random_state=RANDOM_STATE,
        )

        try:

            print("\nPreparing saved Kumo context...")

            model.fit_context(
                context,
                feature_cols=features,
            )

            print("Context ready.")

            # Predict Test exactly once per window.
            print("Predicting Test rows...")

            scores = model.predict_scores(
                test_window,
                batch_size=BATCH_SIZE,
            )

            scores = np.asarray(
                scores,
                dtype=float,
            ).reshape(-1)

            if len(scores) != len(test_window):
                raise ValueError("Unexpected prediction count.")

            if not np.isfinite(scores).all():
                raise ValueError("Invalid Test prediction scores.")

            if ((scores < 0) | (scores > 1)).any():
                raise ValueError("Test scores are outside [0,1].")

            threshold = THRESHOLDS[window]

            # --------------------------------------------
            # ALL TEST COHORT
            # --------------------------------------------

            all_summary, all_daily = evaluate_cohort(
                test_window,
                scores,
                window,
                "all",
                threshold,
            )

            summaries.append(all_summary)
            daily_results.append(all_daily)

            # --------------------------------------------
            # UNSEEN TEST COHORT
            # Reuse the exact same model scores.
            # --------------------------------------------

            unseen_mask = (
                test_window["seen_in_train"]
                .eq(False)
                .to_numpy()
            )

            unseen_scores = scores[unseen_mask]

            unseen_summary, unseen_daily = evaluate_cohort(
                unseen_df,
                unseen_scores,
                window,
                "unseen",
                threshold,
            )

            summaries.append(unseen_summary)
            daily_results.append(unseen_daily)

            # --------------------------------------------
            # SAVE PREDICTIONS
            # --------------------------------------------

            pred = test_window[
                [
                    "run_id",
                    "sim_id",
                    "observation_day",
                    "window_hours",
                    "is_fraud",
                    "seen_in_train",
                ]
            ].copy()

            pred["model_name"] = "Kumo-Tabular"
            pred["y_score"] = scores
            pred["threshold"] = threshold
            pred["y_pred"] = (
                scores >= threshold
            ).astype(int)

            predictions.append(pred)

            save_results(
                summaries,
                daily_results,
                predictions,
            )

            print("\nALL TEST RESULTS")

            for key in (
                "pr_auc",
                "roc_auc",
                "precision",
                "recall",
                "f1_score",
                "false_positive_rate",
                "precision_at_budget",
                "recall_at_budget",
                "mean_daily_precision",
            ):
                print(
                    f"{key}: {all_summary.get(key)}"
                )

            print("\nUNSEEN TEST RESULTS")

            for key in (
                "pr_auc",
                "roc_auc",
                "precision",
                "recall",
                "f1_score",
                "false_positive_rate",
                "precision_at_budget",
                "recall_at_budget",
                "mean_daily_precision",
            ):
                print(
                    f"{key}: {unseen_summary.get(key)}"
                )

            print(
                "\nWindow runtime:",
                round(time.perf_counter() - window_started, 1),
                "seconds",
            )

        finally:

            if model.is_fitted_:
                model.clear()

            print(f"Kumo {window}h context cleared.")

    save_results(
        summaries,
        daily_results,
        predictions,
    )

    print("\n" + "=" * 70)
    print("KUMO FINAL TEST COMPLETED")
    print("=" * 70)

    print(
        "Total runtime:",
        round(time.perf_counter() - started, 2),
        "seconds",
    )

    print("\nReports saved to:")
    print(REPORT_DIR)

    print("\nKUMO FINAL TEST: SUCCESS")


if __name__ == "__main__":
    main()
