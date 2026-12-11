
"""
Voyager - SIM-Box Fraud Detection
H4 Robustness Evaluation

Role 5: Evaluation & XAI Specialist

PURPOSE
-------
Evaluate generalization from naive SIM-box fraud
to unseen advanced fraud strategies.

EXPERIMENT
----------
1. Train exclusively on naive training simulations.
2. Evaluate on separate naive validation simulations.
3. Evaluate on advanced validation simulations.
4. Compare performance across scenario families.

IMPORTANT
---------
- No advanced simulations are used for fitting.
- Preprocessing is fitted on naive training data only.
- The held-out test dataset is not loaded.
- Existing model checkpoints are not modified.
- Model parameters are fixed for this experiment.
- Strict 1h and 6h windows require complete observations.
- Nominal 24h windows represent end-of-day assessments.

Run:

    python -m src.evaluation.robustness --model hist_gb --window-hours 24
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.extract import load_config

from src.data.split import (
    infer_scenario_family,
    _build_equivalence_groups,
)

from src.models.baselines import (
    build_baseline_pipeline,
)

from src.models.pipeline import (
    build_model_pipeline,
    prepare_xy,
    predict_scores,
    evaluate_with_shared_metrics,
)

from src.models.tree_models import (
    build_hist_gb_estimator,
    get_tree_estimator,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

NAIVE_FAMILY = "all_naive"

ADVANCED_FAMILIES = (
    "advanced_mobility",
    "advanced_social",
    "advanced_traffic",
    "all_advanced",
)

KNOWN_FAMILIES = {
    NAIVE_FAMILY,
    *ADVANCED_FAMILIES,
}

SUPPORTED_MODELS = (
    "logreg",
    "hist_gb",
    "xgboost",
    "catboost",
)

SUPPORTED_WINDOWS = (1, 6, 24)

DEFAULT_THRESHOLD = 0.5
DEFAULT_ALERT_BUDGET = 10
DEFAULT_SEED = 44

DEFAULT_OUTPUT_DIR = Path(
    "data/processed/robustness"
)

REQUIRED_COLUMNS = [
    "run_id",
    "sim_id",
    "window_hours",
    "is_fraud",
    "split",
    "is_window_complete",
]


# =========================================================
# 2. IDENTIFY SCENARIO FAMILIES
# =========================================================

def get_fraud_family(run_id):
    """
    Identify the fraud strategy associated with a run.

    The scenario family is used only for experiment
    selection and reporting, never as a model feature.
    """

    family = infer_scenario_family(str(run_id))

    if family not in KNOWN_FAMILIES:
        raise ValueError(
            f"Unknown fraud scenario family: {family}"
        )

    return family


# =========================================================
# 3. VALIDATE DATASET PARTITIONS
# =========================================================

def validate_partition(df, expected_split):
    """Check the input dataset before selecting rows."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            f"{expected_split} dataset is empty."
        )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Required dataset metadata contains missing values."
        )

    if not df["split"].eq(expected_split).all():
        raise ValueError(
            f"Expected only {expected_split} rows."
        )

    if not df["is_fraud"].isin([0, 1]).all():
        raise ValueError(
            "Fraud labels must be binary."
        )

    if not df["window_hours"].isin(
        SUPPORTED_WINDOWS
    ).all():
        raise ValueError(
            "Invalid observation window."
        )

    if not df["is_window_complete"].isin(
        [True, False]
    ).all():
        raise ValueError(
            "Invalid window completeness values."
        )

    keys = [
        "run_id",
        "sim_id",
        "window_hours",
    ]

    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate SIM-window rows."
        )

    for col in ("run_id", "sim_id"):

        if df[col].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"Empty identifier in {col}."
            )

    label_counts = (
        df.groupby(["run_id", "sim_id"])
        ["is_fraud"]
        .nunique()
    )

    if (label_counts > 1).any():
        raise ValueError(
            "Inconsistent SIM labels across windows."
        )


# =========================================================
# 4. VERIFY RUN ISOLATION
# =========================================================

def verify_run_isolation(train, validation):
    """Reject overlapping runs or related variant groups."""

    train_runs = set(train["run_id"])
    validation_runs = set(validation["run_id"])

    overlap = train_runs & validation_runs

    if overlap:
        raise ValueError(
            f"Training/validation run overlap: "
            f"{sorted(overlap)}"
        )

    all_runs = sorted(
        train_runs | validation_runs
    )

    groups = _build_equivalence_groups(all_runs)

    train_groups = {
        groups[run_id]
        for run_id in train_runs
    }

    validation_groups = {
        groups[run_id]
        for run_id in validation_runs
    }

    overlapping_groups = (
        train_groups & validation_groups
    )

    if overlapping_groups:
        raise ValueError(
            "Related simulation variants cross "
            "training and validation partitions."
        )


# =========================================================
# 5. SELECT OBSERVATION WINDOWS
# =========================================================

def select_window(df, window_hours):
    """
    Select a single observation window.

    Strict 1h and 6h experiments use complete windows.

    Nominal 24h experiments retain all available
    end-of-day observations.
    """

    if window_hours not in SUPPORTED_WINDOWS:
        raise ValueError(
            "Supported windows are 1, 6 and 24 hours."
        )

    selected = df.loc[
        df["window_hours"] == window_hours
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No rows for the {window_hours}h window."
        )

    selected["scenario_family"] = (
        selected["run_id"].map(get_fraud_family)
    )

    return selected


def select_eligible_rows(df, window_hours):
    """Apply the agreed observation eligibility policy."""

    if window_hours in (1, 6):

        return df.loc[
            df["is_window_complete"].astype(bool)
        ].copy()

    # The 24h rows are end-of-day observations.
    return df.copy()


# =========================================================
# 6. BUILD THE ROBUSTNESS MODEL
# =========================================================

def build_robustness_model(
    model_name,
    random_seed=DEFAULT_SEED,
):
    """
    Build a fresh, unfitted model.

    Parameters are fixed rather than selected using
    advanced validation performance.
    """

    if model_name == "logreg":

        return build_baseline_pipeline(
            random_seed=random_seed
        )

    if model_name == "hist_gb":

        estimator = build_hist_gb_estimator(
            random_seed=random_seed,
            max_depth=4,
            max_iter=200,
            learning_rate=0.05,
            class_weight="balanced",
            early_stopping=False,
        )

        return build_model_pipeline(
            estimator,
            scale_numeric=False,
        )

    if model_name == "xgboost":

        estimator = get_tree_estimator(
            "xgboost",
            random_seed=random_seed,
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=1.0,
            n_jobs=4,
        )

        return build_model_pipeline(
            estimator,
            scale_numeric=False,
        )

    if model_name == "catboost":

        estimator = get_tree_estimator(
            "catboost",
            random_seed=random_seed,
            iterations=300,
            depth=4,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            thread_count=4,
            allow_writing_files=False,
        )

        return build_model_pipeline(
            estimator,
            scale_numeric=False,
        )

    raise ValueError(
        f"Unsupported robustness model: {model_name}"
    )


# =========================================================
# 7. EVALUATE ONE SCENARIO GROUP
# =========================================================

def evaluate_group(
    pipeline,
    feature_columns,
    represented,
    group_name,
    model_name,
    window_hours,
    threshold,
    daily_alert_budget,
):
    """Evaluate the same fitted model on one scenario group."""

    eligible = select_eligible_rows(
        represented,
        window_hours,
    )

    if eligible.empty:
        raise ValueError(
            f"No eligible rows in group: {group_name}"
        )

    # Reuse the approved training feature order.
    scores = predict_scores(
        pipeline,
        eligible,
        feature_cols=feature_columns,
    )

    # Reuse Hamzah's shared evaluation metrics.
    metrics = evaluate_with_shared_metrics(
        eligible,
        scores,
        model_name=model_name,
        daily_alert_budget=daily_alert_budget,
        threshold=threshold,
        default_window_hours=window_hours,
    )

    daily_details = metrics.pop("daily_details")

    represented_fraud = int(
        represented["is_fraud"].sum()
    )

    eligible_fraud = int(
        eligible["is_fraud"].sum()
    )

    metrics.update({
        "scenario_group": group_name,
        "represented_runs": represented["run_id"].nunique(),
        "evaluated_runs": eligible["run_id"].nunique(),
        "represented_sims": len(represented),
        "represented_fraud_sims": represented_fraud,
        "excluded_incomplete_sims": (
            len(represented) - len(eligible)
        ),
        "excluded_incomplete_fraud": (
            represented_fraud - eligible_fraud
        ),
        "fraud_prevalence": (
            eligible_fraud / len(eligible)
        ),
        "evaluation_split": "validation",
        "training_strategy": "naive_only",
    })

    daily_details = daily_details.assign(
        scenario_group=group_name,
        evaluation_split="validation",
    )

    return metrics, daily_details


# =========================================================
# 8. RUN THE ROBUSTNESS EXPERIMENT
# =========================================================

def run_robustness_experiment(
    train,
    validation,
    model_name="hist_gb",
    window_hours=24,
    threshold=DEFAULT_THRESHOLD,
    daily_alert_budget=DEFAULT_ALERT_BUDGET,
    random_seed=DEFAULT_SEED,
    dual_population=False,
):
    """
    Fit exclusively on naive training simulations.

    Evaluate the same fitted model on:
    - Naive validation.
    - Combined advanced validation.
    - Each available advanced validation family.

    Returns the fitted pipeline, training feature names,
    summary metrics and daily alert details.
    """

    if (
        not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    if (
        not isinstance(
            daily_alert_budget,
            (int, np.integer),
        )
        or daily_alert_budget < 1
    ):
        raise ValueError(
            "Alert budget must be a positive integer."
        )

    validate_partition(train, "train")

    validate_partition(
        validation,
        "validation",
    )

    verify_run_isolation(
        train,
        validation,
    )

    if dual_population:

        if "seen_in_train" not in validation.columns:
            raise ValueError(
                "Population analysis requires seen_in_train."
            )

        membership = validation["seen_in_train"]

        if (
            not pd.api.types.is_bool_dtype(membership)
            or membership.isna().any()
        ):
            raise ValueError(
                "seen_in_train must contain Boolean values."
            )

        expected_membership = (
            validation["sim_id"].astype(str).isin(
                set(train["sim_id"].astype(str))
            )
        )

        if not np.array_equal(
            membership.to_numpy(),
            expected_membership.to_numpy(),
        ):
            raise ValueError(
                "seen_in_train does not match the training split."
            )

    train_window = select_window(
        train,
        window_hours,
    )

    validation_window = select_window(
        validation,
        window_hours,
    )

    # -----------------------------------------------------
    # Train exclusively on naive simulations.
    # -----------------------------------------------------

    naive_train_all = train_window.loc[
        train_window["scenario_family"] == NAIVE_FAMILY
    ].copy()

    naive_train = select_eligible_rows(
        naive_train_all,
        window_hours,
    )

    if naive_train.empty:
        raise ValueError(
            "No eligible naive training rows."
        )

    if naive_train["is_fraud"].nunique() != 2:
        raise ValueError(
            "Naive training requires both fraud "
            "and normal SIMs."
        )

    X_train, y_train, feature_columns = prepare_xy(
        naive_train
    )

    pipeline = build_robustness_model(
        model_name,
        random_seed=random_seed,
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    # -----------------------------------------------------
    # Prepare independent validation groups.
    # -----------------------------------------------------

    naive_validation = validation_window.loc[
        validation_window["scenario_family"] == NAIVE_FAMILY
    ].copy()

    advanced_validation = validation_window.loc[
        validation_window["scenario_family"].isin(
            ADVANCED_FAMILIES
        )
    ].copy()

    if naive_validation.empty:
        raise ValueError(
            "No naive validation simulations."
        )

    if advanced_validation.empty:
        raise ValueError(
            "No advanced validation simulations."
        )

    groups = {
        "naive": naive_validation,
        "advanced_combined": advanced_validation,
    }

    missing_families = []

    for family in ADVANCED_FAMILIES:

        family_data = advanced_validation.loc[
            advanced_validation["scenario_family"] == family
        ]

        if family_data.empty:
            missing_families.append(family)
            continue

        groups[family] = family_data.copy()

    # -----------------------------------------------------
    # Evaluate each group using the SAME trained model.
    # -----------------------------------------------------

    summary_rows = []
    daily_tables = []

    naive_fit_ids = set(
        naive_train["sim_id"].astype(str)
    )

    for group_name, group_data in groups.items():

        populations = {
            "all_sims": group_data,
        }

        if dual_population:

            populations = {
                "new_sims": group_data.loc[
                    ~group_data["seen_in_train"]
                ],

                "all_sims": group_data,

                "naive_fit_unseen": group_data.loc[
                    ~group_data["sim_id"].astype(str)
                    .isin(naive_fit_ids)
                ],
            }

        for population, population_data in populations.items():

            eligible = select_eligible_rows(
                population_data,
                window_hours,
            )

            if eligible.empty:

                raise ValueError(
                    f"No eligible rows for "
                    f"{group_name}/{population}."
                )

            metrics, daily = evaluate_group(
                pipeline=pipeline,
                feature_columns=feature_columns,
                represented=population_data,
                group_name=group_name,
                model_name=model_name,
                window_hours=window_hours,
                threshold=threshold,
                daily_alert_budget=daily_alert_budget,
            )

            if dual_population:

                metrics["population"] = population

                daily["population"] = population

            summary_rows.append(metrics)
            daily_tables.append(daily)

    summary = pd.DataFrame(summary_rows)

    daily_details = pd.concat(
        daily_tables,
        ignore_index=True,
    )

    training_info = {
        "model_name": model_name,
        "window_hours": window_hours,
        "training_runs": sorted(
            naive_train["run_id"].unique().tolist()
        ),
        "n_training_runs": (
            naive_train["run_id"].nunique()
        ),
        "n_training_sims": len(naive_train),
        "n_training_fraud": int(
            naive_train["is_fraud"].sum()
        ),
        "n_training_normal": int(
            (naive_train["is_fraud"] == 0).sum()
        ),
        "excluded_incomplete_training_sims": (
            len(naive_train_all) - len(naive_train)
        ),
        "excluded_advanced_training_runs": (
            train_window.loc[
                train_window["scenario_family"].isin(
                    ADVANCED_FAMILIES
                ),
                "run_id",
            ].nunique()
        ),
        "feature_columns": list(feature_columns),
        "threshold": threshold,
        "daily_alert_budget": daily_alert_budget,
        "random_seed": random_seed,
        "missing_advanced_validation_families": (
            missing_families
        ),
    }

    if dual_population:

        comparison_frames = []

        for population, frame in summary.groupby(
            "population",
            sort=False,
        ):

            comparison_frames.append(
                compare_robustness(frame).assign(
                    population=population
                )
            )

        comparison = pd.concat(
            comparison_frames,
            ignore_index=True,
        )

        training_info["population_analysis"] = True

        training_info["unique_naive_fit_sim_ids"] = (
            len(naive_fit_ids)
        )

    else:

        comparison = compare_robustness(summary)

    return {
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "training_info": training_info,
        "summary": summary,
        "daily_details": daily_details,
        "comparison": comparison,
    }


# =========================================================
# 9. COMPARE NAIVE AND ADVANCED PERFORMANCE
# =========================================================

def compare_robustness(summary):
    """
    Calculate absolute differences between advanced
    and naive validation performance.

    Difference = Advanced metric - Naive metric.

    These are descriptive differences, not proof
    that fraud strategy alone caused the change.
    """

    indexed = summary.set_index(
        "scenario_group"
    )

    naive = indexed.loc["naive"]

    advanced = indexed.loc[
        "advanced_combined"
    ]

    metrics = [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "precision_at_budget",
        "recall_at_budget",
    ]

    rows = []

    for metric in metrics:

        naive_value = float(naive[metric])

        advanced_value = float(
            advanced[metric]
        )

        rows.append({
            "metric": metric,
            "naive": naive_value,
            "advanced": advanced_value,
            "advanced_minus_naive": (
                advanced_value - naive_value
            ),
        })

    return pd.DataFrame(rows)


# =========================================================
# 10. SAVE AND DISPLAY RESULTS
# =========================================================

def save_robustness_results(
    result,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Save result tables without modifying model checkpoints."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    info = result["training_info"]

    prefix = (
        f"{info['model_name']}_"
        f"{info['window_hours']}h"
    )

    paths = {}

    for name in (
        "summary",
        "daily_details",
        "comparison",
    ):

        path = output_dir / (
            f"{prefix}_{name}.csv"
        )

        result[name].to_csv(
            path,
            index=False,
        )

        paths[name] = path

    return paths


def print_results(result):
    """Display training details and evaluation metrics."""

    info = result["training_info"]

    print("\n========== TRAINING INFORMATION ==========")

    for name, value in info.items():

        print(f"{name}: {value}")

    print("\n========== VALIDATION RESULTS ==========")

    columns = [
        "scenario_group",
        "evaluated_runs",
        "n_examples",
        "n_fraud",
        "fraud_prevalence",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "precision_at_budget",
        "recall_at_budget",
    ]

    if "population" in result["summary"].columns:
        columns.insert(0, "population")

    print(
        result["summary"][columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n========== ROBUSTNESS COMPARISON ==========")

    print(
        result["comparison"].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n========== METHODOLOGY NOTES ==========")

    if info["n_training_runs"] < 3:

        print(
            "WARNING: Fewer than three naive training "
            "runs. Results may be sensitive to "
            "simulation-specific behavior."
        )

    if info["missing_advanced_validation_families"]:

        print(
            "WARNING: Some advanced validation "
            "families were unavailable."
        )

    print(
        "Results are based on validation only."
    )

    print(
        "PR-AUC and precision are affected by "
        "differences in fraud prevalence."
    )

    print(
        "Per-family results may represent only "
        "one simulation run."
    )

    print(
        "No held-out model performance was evaluated."
    )


# =========================================================
# 11. COMMAND-LINE ENTRY POINT
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate generalization from naive "
            "to advanced SIM-box fraud."
        )
    )

    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="hist_gb",
    )

    parser.add_argument(
        "--window-hours",
        type=int,
        choices=SUPPORTED_WINDOWS,
        default=24,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
    )

    parser.add_argument(
        "--dual-population",
        action="store_true",
        help=(
            "Evaluate global unseen, all SIMs and "
            "naive-fit unseen populations."
        ),
    )

    args = parser.parse_args()

    config = load_config(args.config)

    seed = int(
        config.get("random_seed", DEFAULT_SEED)
    )

    budget = int(
        config.get("evaluation", {}).get(
            "daily_alert_budget",
            DEFAULT_ALERT_BUDGET,
        )
    )

    # Intentionally load only training and validation.
    # The held-out test file is never accessed.

    train = pd.read_parquet(
        args.processed_dir / "train_features.parquet"
    )

    validation = pd.read_parquet(
        args.processed_dir / "validation_features.parquet"
    )

    result = run_robustness_experiment(
        train=train,
        validation=validation,
        model_name=args.model,
        window_hours=args.window_hours,
        threshold=args.threshold,
        daily_alert_budget=budget,
        random_seed=seed,
        dual_population=args.dual_population,
    )

    print_results(result)

    paths = save_robustness_results(
        result,
        args.output_dir,
    )

    print("\n========== SAVED RESULTS ==========")

    for name, path in paths.items():
        print(f"{name}: {path}")

    print("\nRobustness experiment completed.")


if __name__ == "__main__":
    main()
