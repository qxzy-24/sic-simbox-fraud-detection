from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data" / "processed_unseen" / "validation_features.parquet"
PREDICTIONS_PATH = ROOT / "reports" / "kumo_final_fit" / "kumo_validation_predictions.csv"
CONTEXT_PATH = ROOT / "models" / "checkpoints" / "kumo_contexts" / "kumo_1h_context.parquet"
OUTPUT_DIR = ROOT / "reports" / "kumo_error_analysis_1h"

THRESHOLD = 0.94807060
THRESHOLDS_TO_COMPARE = [0.90, 0.92, 0.94, THRESHOLD]
WINDOW_HOURS = 1
TARGET_FAMILY = "advanced_social"

FEATURES = [
    "call_count", "out_calls", "in_calls", "out_in_ratio",
    "total_duration_sec", "mean_duration_sec", "night_calls",
    "night_call_share", "mean_inter_call_sec", "unique_cells",
    "cell_switches", "data_volume", "out_contacts", "in_contacts",
    "contacts", "callback_share",
]


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def main() -> None:
    for path in (FEATURES_PATH, PREDICTIONS_PATH, CONTEXT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(FEATURES_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    context = pd.read_parquet(CONTEXT_PATH)

    feature_required = [
        "run_id", "sim_id", "window_hours", "is_fraud",
        "is_window_complete", "seen_in_train", *FEATURES,
    ]
    prediction_required = [
        "run_id", "sim_id", "window_hours", "is_fraud",
        "seen_in_train", "y_score",
    ]
    require_columns(features, feature_required, "Validation features")
    require_columns(predictions, prediction_required, "Kumo validation predictions")
    require_columns(context, ["run_id", "is_fraud"], "1h Kumo context")

    # ------------------------------------------------------------
    # 1. Context representation by simulation family and class
    # ------------------------------------------------------------
    context = context.copy()
    context["family"] = context["run_id"].astype(str).str.split("/").str[0]
    context_family = (
        context.groupby(["family", "is_fraud"], observed=True)
        .size().unstack(fill_value=0)
        .rename(columns={0: "normal_rows", 1: "fraud_rows"})
        .reset_index()
    )
    if "normal_rows" not in context_family:
        context_family["normal_rows"] = 0
    if "fraud_rows" not in context_family:
        context_family["fraud_rows"] = 0
    context_family["total_rows"] = context_family["normal_rows"] + context_family["fraud_rows"]
    context_family["fraud_share_within_family"] = (
        context_family["fraud_rows"] / context_family["total_rows"].replace(0, np.nan)
    )
    context_family.to_csv(OUTPUT_DIR / "context_family_representation.csv", index=False)

    # ------------------------------------------------------------
    # 2. Join validation features to the exact Kumo validation scores
    # ------------------------------------------------------------
    features = features.loc[
        (pd.to_numeric(features["window_hours"], errors="coerce") == WINDOW_HOURS)
        & features["is_window_complete"].astype(bool)
    ].copy()
    predictions = predictions.loc[
        pd.to_numeric(predictions["window_hours"], errors="coerce") == WINDOW_HOURS
    ].copy()

    keys = ["run_id", "sim_id", "window_hours"]
    for frame in (features, predictions):
        frame["run_id"] = frame["run_id"].astype(str).str.strip()
        frame["sim_id"] = frame["sim_id"].astype(str).str.strip()
        frame["window_hours"] = pd.to_numeric(frame["window_hours"], errors="raise").astype(int)

    if features.duplicated(keys).any():
        raise ValueError("Validation features contain duplicate run/SIM/window keys.")
    if predictions.duplicated(keys).any():
        raise ValueError("Kumo predictions contain duplicate run/SIM/window keys.")

    merged = features.merge(
        predictions[keys + ["y_score", "is_fraud", "seen_in_train"]],
        on=keys,
        how="inner",
        suffixes=("_feature", "_prediction"),
        validate="one_to_one",
    )

    if len(merged) != len(features) or len(merged) != len(predictions):
        raise ValueError(
            f"Feature/prediction rows do not match: features={len(features)}, "
            f"predictions={len(predictions)}, matched={len(merged)}."
        )

    if not (merged["is_fraud_feature"].astype(int) == merged["is_fraud_prediction"].astype(int)).all():
        raise ValueError("Fraud labels disagree between features and predictions.")
    if not (merged["seen_in_train_feature"].astype(bool) == merged["seen_in_train_prediction"].astype(bool)).all():
        raise ValueError("seen_in_train values disagree between features and predictions.")

    merged["is_fraud"] = merged["is_fraud_feature"].astype(int)
    merged["seen_in_train"] = merged["seen_in_train_feature"].astype(bool)
    merged["family"] = merged["run_id"].astype(str).str.split("/").str[0]
    merged["y_score"] = pd.to_numeric(merged["y_score"], errors="raise")
    merged["y_pred"] = (merged["y_score"] >= THRESHOLD).astype(int)

    unseen = merged.loc[~merged["seen_in_train"]].copy()
    family_data = unseen.loc[unseen["family"] == TARGET_FAMILY].copy()
    if family_data.empty:
        raise ValueError(f"No Validation Unseen rows for {TARGET_FAMILY} at {WINDOW_HOURS}h.")

    family_data["error_group"] = np.select(
        [
            (family_data["is_fraud"] == 1) & (family_data["y_pred"] == 0),
            (family_data["is_fraud"] == 1) & (family_data["y_pred"] == 1),
            (family_data["is_fraud"] == 0) & (family_data["y_pred"] == 1),
        ],
        ["fraud_missed", "fraud_detected", "normal_false_alarm"],
        default="normal_correctly_rejected",
    )

    # ------------------------------------------------------------
    # 3. Family-level Validation metrics at the frozen threshold
    # ------------------------------------------------------------
    fam_rows = []
    for family, group in unseen.groupby("family", sort=True):
        fraud = group["is_fraud"] == 1
        normal = ~fraud
        pred = group["y_score"] >= THRESHOLD
        tp = int((fraud & pred).sum())
        fn = int((fraud & ~pred).sum())
        fp = int((normal & pred).sum())
        tn = int((normal & ~pred).sum())
        fam_rows.append({
            "family": family,
            "rows": len(group),
            "fraud_rows": int(fraud.sum()),
            "normal_rows": int(normal.sum()),
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "true_negatives": tn,
            "fraud_recall": tp / (tp + fn) if tp + fn else np.nan,
            "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
            "mean_fraud_score": group.loc[fraud, "y_score"].mean(),
            "median_fraud_score": group.loc[fraud, "y_score"].median(),
        })
    family_metrics = pd.DataFrame(fam_rows)
    family_metrics.to_csv(OUTPUT_DIR / "validation_1h_unseen_family_metrics.csv", index=False)

    # ------------------------------------------------------------
    # 4. Threshold sensitivity on Validation only
    # ------------------------------------------------------------
    threshold_rows = []
    for threshold in THRESHOLDS_TO_COMPARE:
        for cohort_name, cohort in (("all", merged), ("unseen", unseen)):
            positive = cohort["is_fraud"] == 1
            negative = ~positive
            predicted = cohort["y_score"] >= threshold
            tp = int((positive & predicted).sum())
            fn = int((positive & ~predicted).sum())
            fp = int((negative & predicted).sum())
            tn = int((negative & ~predicted).sum())
            social_fraud = family_data["is_fraud"] == 1
            social_predicted = family_data["y_score"] >= threshold
            social_tp = int((social_fraud & social_predicted).sum())
            social_total = int(social_fraud.sum())
            threshold_rows.append({
                "threshold": threshold,
                "cohort": cohort_name,
                "rows": len(cohort),
                "fraud_recall": tp / (tp + fn) if tp + fn else np.nan,
                "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
                "advanced_social_fraud_detected": social_tp,
                "advanced_social_fraud_total": social_total,
                "advanced_social_recall": social_tp / social_total if social_total else np.nan,
            })
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(OUTPUT_DIR / "validation_1h_threshold_sensitivity.csv", index=False)

    # ------------------------------------------------------------
    # 5. Feature profiles of missed vs detected social fraud
    # ------------------------------------------------------------
    profile_groups = [
        "fraud_missed",
        "fraud_detected",
        "normal_false_alarm",
        "normal_correctly_rejected",
    ]
    profile_rows = []
    for group_name in profile_groups:
        group = family_data.loc[family_data["error_group"] == group_name]
        if group.empty:
            continue
        for feature in FEATURES:
            values = pd.to_numeric(group[feature], errors="coerce")
            valid = values.dropna()
            profile_rows.append({
                "error_group": group_name,
                "feature": feature,
                "rows": len(group),
                "non_missing": int(valid.size),
                "missing_rate": float(values.isna().mean()),
                "zero_rate_non_missing": float((valid == 0).mean()) if len(valid) else np.nan,
                "mean": float(valid.mean()) if len(valid) else np.nan,
                "std": float(valid.std()) if len(valid) > 1 else np.nan,
                "p25": float(valid.quantile(0.25)) if len(valid) else np.nan,
                "median": float(valid.median()) if len(valid) else np.nan,
                "p75": float(valid.quantile(0.75)) if len(valid) else np.nan,
                "p90": float(valid.quantile(0.90)) if len(valid) else np.nan,
            })
    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(OUTPUT_DIR / "advanced_social_feature_profiles.csv", index=False)

    # Save case-level diagnostic rows from Validation only.
    family_data[
        ["run_id", "sim_id", "family", "is_fraud", "y_score", "y_pred", "error_group", *FEATURES]
    ].to_csv(OUTPUT_DIR / "advanced_social_validation_cases.csv", index=False)

    # ------------------------------------------------------------
    # 6. Console summary
    # ------------------------------------------------------------
    print("=" * 72)
    print("KUMO 1H ADVANCED SOCIAL DIAGNOSTIC - VALIDATION ONLY")
    print("=" * 72)
    print("Context family representation:")
    print(context_family.to_string(index=False))
    print("\nUnseen Validation family metrics at frozen threshold:")
    print(family_metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nThreshold sensitivity (Validation only):")
    print(threshold_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nAdvanced Social error-group counts:")
    print(family_data["error_group"].value_counts().to_string())
    print("\nSaved reports to:", OUTPUT_DIR)
    print("No Test data was read or modified.")


if __name__ == "__main__":
    main()
