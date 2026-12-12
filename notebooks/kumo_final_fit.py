
from __future__ import annotations

import sys
import json
import time
from pathlib import Path
from importlib.metadata import version

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.kumo_context import build_class_balanced_context
from src.models.kumo_tabular import KumoTabularClassifier
from src.models.pipeline import (
    select_feature_columns,
    evaluate_with_shared_metrics,
)

from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    DEFAULT_ALERT_BUDGET,
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_DIR = ROOT / "data" / "processed_unseen"

TRAIN_PATH = DATA_DIR / "train_features.parquet"
VALIDATION_PATH = DATA_DIR / "validation_features.parquet"

CONTEXT_OUTPUT_DIR = (
    ROOT / "models" / "checkpoints" / "kumo_contexts"
)

REPORT_DIR = ROOT / "reports" / "kumo_final_fit"

MODEL_SIZE = "small"
DEVICE = "cpu"

RANDOM_STATE = 44
CONTEXT_RANDOM_STATE = 44

BATCH_SIZE = 1024

# Selected settings from our experiments.
WINDOW_SETTINGS = {
    1: {
        "context_size": 5000,
        "positive_share": 0.40,
        "num_estimators": 4,
    },
    6: {
        "context_size": 3000,
        "positive_share": 0.25,
        "num_estimators": 2,
    },
    24: {
        "context_size": 3000,
        "positive_share": 0.25,
        "num_estimators": 1,
    },
}


# =====================================================
# 2. LOAD AND VALIDATE DATA
# =====================================================

def load_data():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(VALIDATION_PATH)

    train = pd.read_parquet(TRAIN_PATH)
    validation = pd.read_parquet(VALIDATION_PATH)

    if train.empty or validation.empty:
        raise ValueError("Training or Validation data is empty.")

    required_train = {
        "run_id",
        "sim_id",
        "window_hours",
        "is_fraud",
        "split",
        "is_window_complete",
    }

    required_val = required_train | {
        "seen_in_train",
    }

    missing_train = required_train - set(train.columns)
    missing_val = required_val - set(validation.columns)

    if missing_train:
        raise ValueError(
            f"Training missing columns: {sorted(missing_train)}"
        )

    if missing_val:
        raise ValueError(
            f"Validation missing columns: {sorted(missing_val)}"
        )

    if not train["split"].astype(str).str.lower().eq("train").all():
        raise ValueError("Training file contains non-training rows.")

    if not validation["split"].astype(str).str.lower().eq("validation").all():
        raise ValueError("Validation file contains unexpected rows.")

    if validation["seen_in_train"].isna().any():
        raise ValueError("Validation seen_in_train contains missing values.")

    if not validation["seen_in_train"].isin([True, False]).all():
        raise ValueError("seen_in_train must contain boolean values.")

    for df in (train, validation):

        df["run_id"] = df["run_id"].astype(str).str.strip()
        df["sim_id"] = df["sim_id"].astype(str).str.strip()

        df["window_hours"] = pd.to_numeric(
            df["window_hours"],
            errors="raise",
        ).astype(int)

        df["is_fraud"] = pd.to_numeric(
            df["is_fraud"],
            errors="raise",
        ).astype(int)

    return train, validation


# =====================================================
# 3. SELECT OBSERVATION WINDOW
# =====================================================

def prepare_window(df, window_hours):

    result = df.loc[
        df["window_hours"] == window_hours
    ].copy()

    # Strict complete-window evaluation for early detection.
    # 24h follows the end-of-run protocol.
    if window_hours in (1, 6):

        result = result.loc[
            result["is_window_complete"].astype(bool)
        ].copy()

    if result.empty:
        raise ValueError(
            f"No eligible observations for {window_hours}h."
        )

    return result


# =====================================================
# 4. SAVE EVALUATION RESULTS
# =====================================================

def save_reports(
    metric_rows,
    daily_frames,
    prediction_frames,
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(metric_rows).to_csv(
        REPORT_DIR / "kumo_validation_summary.csv",
        index=False,
    )

    if daily_frames:

        pd.concat(
            daily_frames,
            ignore_index=True,
        ).to_csv(
            REPORT_DIR / "kumo_validation_daily_details.csv",
            index=False,
        )

    if prediction_frames:

        pd.concat(
            prediction_frames,
            ignore_index=True,
        ).to_csv(
            REPORT_DIR / "kumo_validation_predictions.csv",
            index=False,
        )


# =====================================================
# 5. FINAL CONTEXT SETUP AND VALIDATION
# =====================================================

def main():

    start_total = time.perf_counter()

    CONTEXT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation = load_data()

    feature_columns = select_feature_columns(train)

    if "is_fraud" in feature_columns:
        raise ValueError("Target leakage: is_fraud is a model feature.")

    if "seen_in_train" in feature_columns:
        raise ValueError("seen_in_train must not be a model feature.")

    print("=" * 70)
    print("KUMO FINAL CONTEXT SETUP AND VALIDATION")
    print("=" * 70)

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Features:", len(feature_columns))
    print(feature_columns)

    print("\nModel size:", MODEL_SIZE)
    print("Device:", DEVICE)
    print("Random state:", RANDOM_STATE)

    print("\nSelected window settings:")

    for window, settings in WINDOW_SETTINGS.items():
        print(
            f"{window}h: "
            f"Context={settings['context_size']}, "
            f"Positive share={settings['positive_share']:.0%}, "
            f"Estimators={settings['num_estimators']}"
        )

    # -------------------------------------------------
    # Reports and metadata
    # -------------------------------------------------

    metric_rows = []
    daily_frames = []
    prediction_frames = []

    metadata = {
        "model_type": "Kumo Tabular",
        "training_mode": "In-Context Learning",
        "weight_finetuning": False,
        "sdm_version": version("structured-data-models"),
        "model_size": MODEL_SIZE,
        "device": DEVICE,
        "random_state": RANDOM_STATE,
        "feature_columns": feature_columns,
        "alert_threshold": DEFAULT_THRESHOLD,
        "daily_alert_budget": DEFAULT_ALERT_BUDGET,
        "windows": {},
    }

    # -------------------------------------------------
    # One independent context for each window
    # -------------------------------------------------

    for window_hours, settings in WINDOW_SETTINGS.items():

        print("\n" + "=" * 70)
        print(f"WINDOW: {window_hours}h")
        print("=" * 70)

        window_start = time.perf_counter()

        train_window = prepare_window(
            train,
            window_hours,
        )

        validation_window = prepare_window(
            validation,
            window_hours,
        )

        context_size = settings["context_size"]
        positive_share = settings["positive_share"]
        num_estimators = settings["num_estimators"]

        print("Eligible Training rows:", len(train_window))
        print("Validation rows:", len(validation_window))

        # -------------------------------------------------
        # A. Build context from Training only
        # -------------------------------------------------

        context = build_class_balanced_context(
            train_window,
            context_size=context_size,
            positive_share=positive_share,
            window_hours=window_hours,
            random_state=CONTEXT_RANDOM_STATE,
        )

        expected_fraud = round(
            context_size * positive_share
        )

        expected_normal = (
            context_size - expected_fraud
        )

        actual_fraud = int(
            context["is_fraud"].sum()
        )

        actual_normal = int(
            (context["is_fraud"] == 0).sum()
        )

        if len(context) != context_size:
            raise ValueError(
                f"{window_hours}h: Unexpected context size."
            )

        if actual_fraud != expected_fraud:
            raise ValueError(
                f"{window_hours}h: Incorrect fraud count."
            )

        if actual_normal != expected_normal:
            raise ValueError(
                f"{window_hours}h: Incorrect normal count."
            )

        if not context["split"].astype(str).str.lower().eq("train").all():
            raise ValueError(
                "Context contains non-training rows."
            )

        print("\nContext summary:")
        print("Rows:", len(context))
        print("SIM-Box:", actual_fraud)
        print("Normal:", actual_normal)
        print(
            "Actual positive share:",
            round(actual_fraud / len(context), 4),
        )

        # Save context for later model/API initialization.
        context_path = (
            CONTEXT_OUTPUT_DIR
            / f"kumo_{window_hours}h_context.parquet"
        )

        context.to_parquet(
            context_path,
            index=False,
        )

        print("Context saved:", context_path)

        # -------------------------------------------------
        # B. Verify Validation Unseen cohort
        # -------------------------------------------------

        unseen_mask = (
            validation_window["seen_in_train"].eq(False)
        )

        validation_unseen = validation_window.loc[
            unseen_mask
        ].copy()

        if validation_unseen.empty:
            raise ValueError(
                f"{window_hours}h: Validation Unseen is empty."
            )

        if validation_unseen["is_fraud"].nunique() != 2:
            raise ValueError(
                f"{window_hours}h: Validation Unseen "
                "must contain both classes."
            )

        train_sim_ids = set(
            train_window["sim_id"].astype(str).str.strip()
        )

        unseen_sim_ids = set(
            validation_unseen["sim_id"].astype(str).str.strip()
        )

        overlap = train_sim_ids.intersection(unseen_sim_ids)

        if overlap:
            raise AssertionError(
                f"SIM leakage detected for {window_hours}h: "
                f"{len(overlap)} IDs."
            )

        print("\nValidation Unseen:")
        print("Rows:", len(validation_unseen))
        print(
            "SIM-Box:",
            int(validation_unseen["is_fraud"].sum()),
        )
        print(
            "Normal:",
            int((validation_unseen["is_fraud"] == 0).sum()),
        )
        print("SIM overlap:", len(overlap))

        # -------------------------------------------------
        # C. Initialize and fit Kumo context
        # -------------------------------------------------

        model = KumoTabularClassifier(
            size=MODEL_SIZE,
            device=DEVICE,
            num_estimators=num_estimators,
            estimator_batch_size=1,
            random_state=RANDOM_STATE,
        )

        try:

            print("\nPreparing Kumo context...")

            model.fit_context(
                context,
                feature_cols=feature_columns,
            )

            print("Kumo context successfully prepared.")

            print("\nActive context:")
            print(model.get_context_summary())

            # -------------------------------------------------
            # D. Predict all Validation SIMs
            # -------------------------------------------------

            print("\nPredicting Validation All...")

            all_scores = model.predict_scores(
                validation_window,
                batch_size=BATCH_SIZE,
            )

            all_metrics = evaluate_with_shared_metrics(
                validation_window,
                all_scores,
                model_name="Kumo-Tabular",
                daily_alert_budget=DEFAULT_ALERT_BUDGET,
                threshold=DEFAULT_THRESHOLD,
                default_window_hours=window_hours,
            )

            all_summary = {
                key: value
                for key, value in all_metrics.items()
                if key != "daily_details"
            }

            metric_rows.append({
                "cohort": "all",
                "context_size": context_size,
                "positive_share": positive_share,
                "num_estimators": num_estimators,
                **all_summary,
            })

            all_daily = all_metrics["daily_details"].copy()
            all_daily["cohort"] = "all"
            daily_frames.append(all_daily)

            # -------------------------------------------------
            # E. Evaluate Unseen using the SAME predictions
            # -------------------------------------------------

            unseen_scores = all_scores[unseen_mask.to_numpy()]

            unseen_metrics = evaluate_with_shared_metrics(
                validation_unseen,
                unseen_scores,
                model_name="Kumo-Tabular",
                daily_alert_budget=DEFAULT_ALERT_BUDGET,
                threshold=DEFAULT_THRESHOLD,
                default_window_hours=window_hours,
            )

            unseen_summary = {
                key: value
                for key, value in unseen_metrics.items()
                if key != "daily_details"
            }

            metric_rows.append({
                "cohort": "unseen",
                "context_size": context_size,
                "positive_share": positive_share,
                "num_estimators": num_estimators,
                **unseen_summary,
            })

            unseen_daily = unseen_metrics["daily_details"].copy()
            unseen_daily["cohort"] = "unseen"
            daily_frames.append(unseen_daily)

            # -------------------------------------------------
            # F. Save row-level predictions
            # -------------------------------------------------

            prediction_frame = validation_window[
                [
                    "run_id",
                    "sim_id",
                    "window_hours",
                    "is_fraud",
                    "seen_in_train",
                ]
            ].copy()

            if "observation_day" in validation_window.columns:
                prediction_frame["observation_day"] = (
                    validation_window["observation_day"].to_numpy()
                )

            prediction_frame["model_name"] = "Kumo-Tabular"
            prediction_frame["y_score"] = all_scores

            prediction_frames.append(prediction_frame)

            # Save reports after every completed window.
            save_reports(
                metric_rows,
                daily_frames,
                prediction_frames,
            )

            # -------------------------------------------------
            # G. Save metadata
            # -------------------------------------------------

            metadata["windows"][str(window_hours)] = {
                "context_size": context_size,
                "positive_share": positive_share,
                "num_estimators": num_estimators,
                "context_path": str(
                    context_path.relative_to(ROOT)
                ),
                "context_fraud": actual_fraud,
                "context_normal": actual_normal,
                "validation_rows": len(validation_window),
                "validation_unseen_rows": len(validation_unseen),
            }

            metadata_path = (
                CONTEXT_OUTPUT_DIR / "metadata.json"
            )

            with open(
                metadata_path,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    metadata,
                    file,
                    indent=2,
                )

            print("\nValidation results:")

            print("\nALL:")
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
                if key in all_metrics:
                    print(f"{key}: {all_metrics[key]}")

            print("\nUNSEEN:")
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
                if key in unseen_metrics:
                    print(f"{key}: {unseen_metrics[key]}")

            print(
                f"\nWindow runtime: "
                f"{time.perf_counter() - window_start:.1f}s"
            )

        finally:

            if model.is_fitted_:
                model.clear()

            print(f"Kumo {window_hours}h context cleared.")

    # -------------------------------------------------
    # Final report
    # -------------------------------------------------

    save_reports(
        metric_rows,
        daily_frames,
        prediction_frames,
    )

    elapsed = time.perf_counter() - start_total

    print("\n" + "=" * 70)
    print("KUMO FINAL CONTEXT SETUP COMPLETED")
    print("=" * 70)

    print("Total runtime:", round(elapsed, 2), "seconds")

    print("\nSaved contexts:")
    print(CONTEXT_OUTPUT_DIR)

    print("\nValidation summary:")
    print(REPORT_DIR / "kumo_validation_summary.csv")

    print("\nDaily details:")
    print(REPORT_DIR / "kumo_validation_daily_details.csv")

    print("\nPredictions:")
    print(REPORT_DIR / "kumo_validation_predictions.csv")

    print("\nKUMO FINAL FIT AND VALIDATION: SUCCESS")


if __name__ == "__main__":
    main()
