
"""
Voyager - SIM-Box Fraud Detection
Explainable AI Module (SHAP)

Role 5: Evaluation & XAI Specialist

PURPOSE
-------
Explain why a trained fraud detection model assigns
a particular fraud score to a SIM.

SUPPORTED MODELS
----------------
1. Logistic Regression
   - SHAP LinearExplainer

2. Histogram Gradient Boosting
   - SHAP TreeExplainer

3. XGBoost
   - SHAP TreeExplainer

4. CatBoost
   - Native tree-path-dependent Tree SHAP

All explanation methods use log-odds contributions.

IMPORTANT
---------
- The model must already be trained.
- SHAP background data must come from training data.
- Preprocessing must not be refitted.
- Validation data may be explained during development.
- Held-out test evaluation remains reserved.
- SHAP explains model behavior, not proof of fraud.

Run the fictional demonstration:

    python -m src.evaluation.explainability
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from scipy.special import expit

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.validation import check_is_fitted


# =========================================================
# 1. CONFIGURATION
# =========================================================

DEFAULT_THRESHOLD = 0.5

RANDOM_SEED = 42

BACKGROUND_SIZE = 100

DEFAULT_OUTPUT_DIR = Path(
    "data/processed/shap_demo"
)

ADDITIVITY_RTOL = 1e-4
ADDITIVITY_ATOL = 1e-5


# =========================================================
# 2. VALIDATE THE TRAINED PIPELINE
# =========================================================

def _validate_pipeline(
    pipeline,
    expected_model_type,
):
    """
    Verify that the pipeline is fitted and contains
    the expected binary classification model.
    """

    if not isinstance(pipeline, Pipeline):

        raise TypeError(
            "Expected a fitted sklearn Pipeline."
        )

    if (
        "model" not in pipeline.named_steps
        or pipeline.steps[-1][0] != "model"
    ):

        raise ValueError(
            "The final pipeline step must be named 'model'."
        )

    model = pipeline.named_steps["model"]

    if not isinstance(
        model,
        expected_model_type,
    ):

        raise TypeError(
            f"Expected {expected_model_type.__name__}."
        )

    if callable(getattr(model, "is_fitted", None)):

        if not model.is_fitted():
            raise ValueError("The model must be fitted.")

    else:

        check_is_fitted(model)

    if not np.array_equal(
        model.classes_,
        np.array([0, 1]),
    ):

        raise ValueError(
            "The model must use binary labels 0 and 1."
        )

    if not hasattr(
        pipeline,
        "feature_names_in_",
    ):

        raise ValueError(
            "The pipeline must be trained using "
            "named DataFrame features."
        )

    feature_names = list(
        pipeline.feature_names_in_
    )

    return model, feature_names


# =========================================================
# 3. VALIDATE AND ORDER FEATURE DATA
# =========================================================

def _validate_features(
    frame,
    feature_names,
    frame_name,
):
    """
    Validate the feature schema and preserve
    the exact feature order used during training.
    """

    if not isinstance(
        frame,
        pd.DataFrame,
    ):

        raise TypeError(
            f"{frame_name} must be a pandas DataFrame."
        )

    if frame.empty:

        raise ValueError(
            f"{frame_name} cannot be empty."
        )

    if frame.columns.duplicated().any():

        raise ValueError(
            f"{frame_name} contains duplicate columns."
        )

    missing = (
        set(feature_names)
        - set(frame.columns)
    )

    unexpected = (
        set(frame.columns)
        - set(feature_names)
    )

    if missing or unexpected:

        raise ValueError(
            f"{frame_name} feature mismatch. "
            f"Missing: {sorted(missing)}; "
            f"Unexpected: {sorted(unexpected)}"
        )

    return frame[feature_names].copy()


# =========================================================
# 4. PREPARE THE SHAP BACKGROUND AND INPUTS
# =========================================================

def _prepare_shap_inputs(
    pipeline,
    X_train,
    X_explain,
    feature_names,
):
    """
    Select a training-only SHAP background and
    transform both datasets using fitted preprocessing.

    No preprocessing is fitted or modified here.
    """

    X_train = _validate_features(
        X_train,
        feature_names,
        "X_train",
    )

    X_explain = _validate_features(
        X_explain,
        feature_names,
        "X_explain",
    )

    # Select a small, reproducible background sample
    # exclusively from training data.

    background = X_train.sample(
        n=min(
            BACKGROUND_SIZE,
            len(X_train),
        ),
        random_state=RANDOM_SEED,
    )

    # Apply preprocessing without refitting it.

    preprocessing = pipeline[:-1]

    if len(preprocessing.steps) > 0:

        transformed_names = list(
            preprocessing.get_feature_names_out(
                feature_names
            )
        )

        if transformed_names != feature_names:

            raise ValueError(
                "Preprocessing changed the feature schema. "
                "SHAP feature mapping requires review."
            )

        background_transformed = (
            preprocessing.transform(background)
        )

        explain_transformed = (
            preprocessing.transform(X_explain)
        )

    else:

        background_transformed = (
            background.to_numpy()
        )

        explain_transformed = (
            X_explain.to_numpy()
        )

    background_transformed = np.asarray(
        background_transformed,
        dtype=float,
    )

    explain_transformed = np.asarray(
        explain_transformed,
        dtype=float,
    )

    expected_shape = (
        len(X_explain),
        len(feature_names),
    )

    if explain_transformed.shape != expected_shape:

        raise ValueError(
            "Transformed feature dimensions "
            "do not match the original feature schema."
        )

    if background_transformed.shape != (
        len(background),
        len(feature_names),
    ):

        raise ValueError(
            "Invalid transformed background dimensions."
        )

    return (
        X_explain,
        background_transformed,
        explain_transformed,
    )


# =========================================================
# 5. VERIFY SHAP ADDITIVITY
# =========================================================

def _verify_and_build_explanation(
    raw_explanation,
    pipeline,
    X_explain,
    feature_names,
    raw_predictions=None,
):
    """
    Verify that SHAP contributions reconstruct
    the trained pipeline's actual predictions.

    SHAP identity:

        raw_prediction =
            base_value + sum(SHAP contributions)

    For binary Logistic Regression and Histogram
    Gradient Boosting, the raw prediction is log-odds.

    Convert log-odds to a probability using:

        probability = sigmoid(raw_prediction)
    """

    values = np.asarray(
        raw_explanation.values,
        dtype=float,
    )

    base_values = np.asarray(
        raw_explanation.base_values,
        dtype=float,
    ).reshape(-1)

    expected_shape = (
        len(X_explain),
        len(feature_names),
    )

    # Allow a singleton output dimension.

    if values.shape == (
        len(X_explain),
        len(feature_names),
        1,
    ):

        values = values[:, :, 0]

    if values.shape != expected_shape:

        raise ValueError(
            f"Unexpected SHAP output shape: "
            f"{values.shape}. "
            f"Expected: {expected_shape}."
        )

    # Some explainers return a single base value.

    if base_values.size == 1:

        base_values = np.repeat(
            base_values[0],
            len(X_explain),
        )

    if base_values.shape != (
        len(X_explain),
    ):

        raise ValueError(
            "Unexpected SHAP base-value dimensions."
        )

    if (
        not np.isfinite(values).all()
        or not np.isfinite(base_values).all()
    ):

        raise ValueError(
            "SHAP returned non-finite contributions."
        )

    reconstructed_log_odds = (
        base_values
        + values.sum(axis=1)
    )

    if raw_predictions is None:

        raw_predictions = pipeline.decision_function(
            X_explain
        )

    actual_log_odds = np.asarray(
        raw_predictions,
        dtype=float,
    ).reshape(-1)

    if (
        actual_log_odds.shape != (len(X_explain),)
        or not np.isfinite(actual_log_odds).all()
    ):
        raise ValueError(
            "Invalid raw model prediction dimensions or values."
        )

    # Check raw model predictions.

    np.testing.assert_allclose(

        reconstructed_log_odds,

        actual_log_odds,

        rtol=ADDITIVITY_RTOL,

        atol=ADDITIVITY_ATOL,

        err_msg=(
            "SHAP contributions do not reconstruct "
            "the model's raw predictions."
        ),
    )

    # Convert log-odds to fraud probabilities.

    reconstructed_probabilities = expit(
        reconstructed_log_odds
    )

    probabilities = np.asarray(
        pipeline.predict_proba(
            X_explain
        )[:, 1],
        dtype=float,
    )

    # Check predicted probabilities.

    np.testing.assert_allclose(

        reconstructed_probabilities,

        probabilities,

        rtol=ADDITIVITY_RTOL,

        atol=ADDITIVITY_ATOL,

        err_msg=(
            "SHAP probabilities do not match "
            "the model's actual predictions."
        ),
    )

    # Keep original feature values for presentation.
    #
    # The SHAP contributions themselves explain
    # the model after fitted preprocessing.

    explanation = shap.Explanation(

        values=values,

        base_values=base_values,

        data=X_explain.to_numpy(
            dtype=float,
            na_value=np.nan,
        ),

        feature_names=feature_names,
    )

    return explanation, probabilities


# =========================================================
# 6. LOGISTIC REGRESSION SHAP
# =========================================================

def explain_logistic_regression(
    pipeline,
    X_train,
    X_explain,
):
    """
    Generate log-odds SHAP explanations for a
    fitted Logistic Regression pipeline.

    Returns:
        explanation
        fraud probabilities
    """

    model, feature_names = (
        _validate_pipeline(
            pipeline,
            LogisticRegression,
        )
    )

    (
        X_explain,
        background_transformed,
        explain_transformed,
    ) = _prepare_shap_inputs(

        pipeline,

        X_train,

        X_explain,

        feature_names,
    )

    masker = shap.maskers.Independent(

        background_transformed,

        max_samples=BACKGROUND_SIZE,
    )

    explainer = shap.LinearExplainer(
        model,
        masker,
    )

    raw_explanation = explainer(
        explain_transformed
    )

    return _verify_and_build_explanation(

        raw_explanation,

        pipeline,

        X_explain,

        feature_names,
    )


# =========================================================
# 7. HISTOGRAM GRADIENT BOOSTING SHAP
# =========================================================

def explain_hist_gradient_boosting(
    pipeline,
    X_train,
    X_explain,
):
    """
    Generate log-odds SHAP explanations for a
    fitted Histogram Gradient Boosting pipeline.

    Returns:
        explanation
        fraud probabilities
    """

    model, feature_names = (
        _validate_pipeline(
            pipeline,
            HistGradientBoostingClassifier,
        )
    )

    (
        X_explain,
        background_transformed,
        explain_transformed,
    ) = _prepare_shap_inputs(

        pipeline,

        X_train,

        X_explain,

        feature_names,
    )

    explainer = shap.TreeExplainer(

        model,

        data=background_transformed,

        feature_perturbation="interventional",

        model_output="raw",
    )

    raw_explanation = explainer(
        explain_transformed
    )

    return _verify_and_build_explanation(

        raw_explanation,

        pipeline,

        X_explain,

        feature_names,
    )


# =========================================================
# 8. AUTOMATIC MODEL DISPATCH
# =========================================================



# =========================================================
# XGBOOST SHAP
# =========================================================

def explain_xgboost(
    pipeline,
    X_train,
    X_explain,
):
    """Explain a fitted binary XGBoost pipeline."""

    from xgboost import XGBClassifier

    model, feature_names = _validate_pipeline(
        pipeline,
        XGBClassifier,
    )

    (
        X_explain,
        background_transformed,
        explain_transformed,
    ) = _prepare_shap_inputs(
        pipeline,
        X_train,
        X_explain,
        feature_names,
    )

    explainer = shap.TreeExplainer(
        model,
        data=background_transformed,
        feature_perturbation="interventional",
        model_output="raw",
    )

    raw_explanation = explainer(
        explain_transformed
    )

    # XGBoost returns raw log-odds with output_margin.

    raw_predictions = model.predict(
        explain_transformed,
        output_margin=True,
    )

    return _verify_and_build_explanation(
        raw_explanation,
        pipeline,
        X_explain,
        feature_names,
        raw_predictions=raw_predictions,
    )


# =========================================================
# CATBOOST SHAP
# =========================================================

def explain_catboost(
    pipeline,
    X_train,
    X_explain,
):
    """Explain a fitted binary numeric CatBoost pipeline."""

    from catboost import CatBoostClassifier, Pool

    model, feature_names = _validate_pipeline(
        pipeline,
        CatBoostClassifier,
    )

    if model.get_cat_feature_indices():
        raise ValueError(
            "This explanation implementation expects "
            "numerical model features."
        )

    (
        X_explain,
        background_transformed,
        explain_transformed,
    ) = _prepare_shap_inputs(
        pipeline,
        X_train,
        X_explain,
        feature_names,
    )

    # Native tree-path-dependent Tree SHAP uses
    # the fitted model's training-derived statistics.
    # No evaluation labels or reference pool are needed.

    explain_pool = Pool(
        explain_transformed
    )

    shap_matrix = np.asarray(
        model.get_feature_importance(
            data=explain_pool,
            type="ShapValues",
            thread_count=2,
        ),
        dtype=float,
    )

    expected_shape = (
        len(X_explain),
        len(feature_names) + 1,
    )

    if shap_matrix.shape != expected_shape:

        raise ValueError(
            f"Unexpected CatBoost SHAP shape: "
            f"{shap_matrix.shape}; "
            f"expected {expected_shape}."
        )

    # CatBoost returns contributions followed
    # by the expected value in its final column.

    raw_explanation = shap.Explanation(
        values=shap_matrix[:, :-1],
        base_values=shap_matrix[:, -1],
        data=explain_transformed,
        feature_names=feature_names,
    )

    raw_predictions = model.predict(
        explain_pool,
        prediction_type="RawFormulaVal",
    )

    return _verify_and_build_explanation(
        raw_explanation,
        pipeline,
        X_explain,
        feature_names,
        raw_predictions=raw_predictions,
    )


def explain_model(
    pipeline,
    X_train,
    X_explain,
):
    """
    Automatically select the supported SHAP explainer
    based on the pipeline's fitted model.

    This provides a shared entry point for future
    dashboard and case-summary integration.
    """

    if not isinstance(pipeline, Pipeline):

        raise TypeError(
            "Expected a fitted sklearn Pipeline."
        )

    model = pipeline.named_steps.get(
        "model"
    )

    if isinstance(
        model,
        LogisticRegression,
    ):

        return explain_logistic_regression(

            pipeline,

            X_train,

            X_explain,
        )

    if isinstance(
        model,
        HistGradientBoostingClassifier,
    ):

        return explain_hist_gradient_boosting(

            pipeline,

            X_train,

            X_explain,
        )

    model_module = type(model).__module__

    if model_module.startswith("xgboost."):

        return explain_xgboost(
            pipeline,
            X_train,
            X_explain,
        )

    if model_module.startswith("catboost."):

        return explain_catboost(
            pipeline,
            X_train,
            X_explain,
        )

    raise TypeError(
        f"Unsupported model for SHAP: "
        f"{type(model).__name__}."
    )


def get_model_name(pipeline):
    """Return a readable model name."""

    model = pipeline.named_steps.get(
        "model"
    )

    if isinstance(
        model,
        LogisticRegression,
    ):

        return "Logistic Regression"

    if isinstance(
        model,
        HistGradientBoostingClassifier,
    ):

        return "Histogram Gradient Boosting"

    model_module = type(model).__module__

    if model_module.startswith("xgboost."):
        return "XGBoost"

    if model_module.startswith("catboost."):
        return "CatBoost"

    return type(model).__name__


# =========================================================
# 9. STRUCTURED SIM EXPLANATIONS
# =========================================================

def build_sim_explanation(
    explanation,
    probabilities,
    row_index,
    sim_id,
    threshold=DEFAULT_THRESHOLD,
    model_name="Logistic Regression",
):
    """
    Convert a SHAP explanation into a JSON-compatible
    dictionary for one SIM.

    The output can later be consumed by:

        - LLM case-summary generation
        - FastAPI
        - Streamlit dashboard
        - Analyst PDF reports

    Positive contributions increase the model's
    fraud log-odds relative to its background.

    Negative contributions decrease them.
    """

    if (
        not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    values = np.asarray(
        explanation.values,
        dtype=float,
    )

    if values.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional SHAP explanation."
        )

    n_rows = values.shape[0]

    if (
        not isinstance(row_index, (int, np.integer))
        or not 0 <= row_index < n_rows
    ):

        raise IndexError(
            "Invalid explanation row index."
        )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if probabilities.shape != (n_rows,):

        raise ValueError(
            "Probability count does not match explanations."
        )

    if (
        not np.isfinite(probabilities).all()
        or not (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()
    ):

        raise ValueError(
            "Invalid fraud probabilities."
        )

    fraud_score = float(
        probabilities[row_index]
    )

    feature_names = list(
        explanation.feature_names
    )

    feature_values = np.asarray(
        explanation.data[row_index],
        dtype=float,
    )

    shap_values = values[row_index]

    base_value = float(
        np.asarray(
            explanation.base_values
        ).reshape(-1)[row_index]
    )

    contributions = []

    for feature, raw_value, shap_value in zip(

        feature_names,

        feature_values,

        shap_values,
    ):

        shap_value = float(
            shap_value
        )

        if shap_value > 0:

            direction = "increases_risk"

        elif shap_value < 0:

            direction = "decreases_risk"

        else:

            direction = "neutral"

        # JSON does not support NaN.
        # Missing original values become null.

        raw_value = (

            float(raw_value)

            if np.isfinite(raw_value)

            else None
        )

        contributions.append({

            "feature": feature,

            "value": raw_value,

            "shap_value": shap_value,

            "direction": direction,
        })

    # Most influential contributions first.

    contributions.sort(

        key=lambda item: abs(
            item["shap_value"]
        ),

        reverse=True,
    )

    return {

        "sim_id": str(sim_id),

        "model_name": model_name,

        "fraud_score": fraud_score,

        "threshold": float(threshold),

        "flagged": bool(
            fraud_score >= threshold
        ),

        "base_value": base_value,

        "shap_unit": "log_odds",

        "feature_contributions": contributions,
    }


def build_tree_sim_explanation(
    explanation,
    probabilities,
    row_index,
    sim_id,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Create a Histogram Gradient Boosting explanation
    using the shared structured explanation format.
    """

    return build_sim_explanation(

        explanation,

        probabilities,

        row_index,

        sim_id,

        threshold=threshold,

        model_name="Histogram Gradient Boosting",
    )


# =========================================================
# 10. GLOBAL FEATURE IMPORTANCE
# =========================================================

def calculate_global_importance(
    explanation,
):
    """
    Calculate mean absolute SHAP contribution
    for each feature across the explained rows.

    Larger values indicate greater average
    influence on model predictions.

    This describes the supplied explanation sample,
    not automatically the complete dataset.
    """

    values = np.asarray(
        explanation.values,
        dtype=float,
    )

    if (
        values.ndim != 2
        or values.shape[0] == 0
    ):

        raise ValueError(
            "Expected a nonempty two-dimensional "
            "SHAP explanation."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "SHAP values must be finite."
        )

    importance = np.abs(
        values
    ).mean(axis=0)

    result = pd.DataFrame({

        "feature": list(
            explanation.feature_names
        ),

        "mean_abs_shap": importance,
    })

    return (

        result.sort_values(

            "mean_abs_shap",

            ascending=False,
        )

        .reset_index(drop=True)
    )


# =========================================================
# 11. SAVE SHAP PLOTS
# =========================================================

def save_shap_plots(
    explanation,
    output_dir=DEFAULT_OUTPUT_DIR,
    row_index=0,
):
    """
    Save:

    1. Waterfall plot for one SIM.
    2. Global mean absolute SHAP importance plot.
    """

    import matplotlib.pyplot as plt

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    if not 0 <= row_index < len(explanation.values):

        raise IndexError(
            "Invalid waterfall plot row index."
        )

    waterfall_path = (
        output_dir / "shap_waterfall.png"
    )

    global_path = (
        output_dir / "shap_global_importance.png"
    )

    # Local explanation.

    shap.plots.waterfall(

        explanation[row_index],

        max_display=15,

        show=False,
    )

    plt.gcf().savefig(

        waterfall_path,

        dpi=180,

        bbox_inches="tight",
    )

    plt.close()

    # Global explanation.

    shap.plots.bar(

        explanation,

        max_display=15,

        show=False,
    )

    plt.gcf().savefig(

        global_path,

        dpi=180,

        bbox_inches="tight",
    )

    plt.close()

    return {

        "waterfall": waterfall_path,

        "global_importance": global_path,
    }


# =========================================================
# 12. FICTIONAL LOGISTIC REGRESSION DATA
# =========================================================

def make_demo_data():
    """
    Create fictional training and explanation data.

    These values are for demonstration only.
    They are not actual FraudZen observations.
    """

    X_train = pd.DataFrame({

        "call_count_24h": [
            5, 12, 8, 20, 15,
            80, 110, 95, 70, 120,
        ],

        "mean_duration_24h": [
            120, 90, 150, 100, 85,
            25, 30, 40, 35, 20,
        ],

        "unique_cells_24h": [
            6, 4, 7, 5, 3,
            1, 1, 2, 1, 1,
        ],

        "out_contacts": [
            3, 5, 4, 10, 7,
            60, 85, 72, 50, 95,
        ],

        "callback_share": [
            0.80, 0.65, 0.90, 0.55, 0.70,
            0.02, 0.01, 0.04, 0.08, 0.00,
        ],
    }).astype(float)

    y_train = np.array([

        0, 0, 0, 0, 0,

        1, 1, 1, 1, 1,
    ])

    X_explain = pd.DataFrame({

        "call_count_24h": [
            95.0,
            8.0,
            45.0,
        ],

        "mean_duration_24h": [
            32.0,
            125.0,
            70.0,
        ],

        "unique_cells_24h": [
            1.0,
            6.0,
            3.0,
        ],

        "out_contacts": [
            72.0,
            4.0,
            35.0,
        ],

        "callback_share": [
            0.01,
            0.75,
            np.nan,
        ],
    })

    return (
        X_train,
        y_train,
        X_explain,
    )


# =========================================================
# 13. FICTIONAL TREE MODEL DATA
# =========================================================

def make_tree_demo_data():
    """
    Create a larger fictional dataset for
    Histogram Gradient Boosting.

    Tree models need more training examples
    to construct meaningful splits.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    y_train = np.array(

        [0] * 80 + [1] * 80
    )

    X_train = pd.DataFrame({

        "call_count": np.concatenate([

            rng.integers(1, 25, 80),

            rng.integers(40, 120, 80),
        ]),

        "mean_duration_sec": np.concatenate([

            rng.uniform(50, 180, 80),

            rng.uniform(10, 70, 80),
        ]),

        "unique_cells": np.concatenate([

            rng.integers(3, 10, 80),

            rng.integers(1, 4, 80),
        ]),

        "out_contacts": np.concatenate([

            rng.integers(1, 15, 80),

            rng.integers(30, 100, 80),
        ]),

        "callback_share": np.concatenate([

            rng.uniform(0.30, 0.90, 80),

            rng.uniform(0.00, 0.15, 80),
        ]),
    }).astype(float)

    # Include missing values to test fitted imputation.

    X_train.loc[

        [0, 15, 90],

        "callback_share",
    ] = np.nan

    X_explain = pd.DataFrame({

        "call_count": [
            95.0,
            8.0,
            45.0,
        ],

        "mean_duration_sec": [
            32.0,
            125.0,
            70.0,
        ],

        "unique_cells": [
            1.0,
            6.0,
            3.0,
        ],

        "out_contacts": [
            72.0,
            4.0,
            35.0,
        ],

        "callback_share": [
            0.01,
            0.75,
            np.nan,
        ],
    })

    return (
        X_train,
        y_train,
        X_explain,
    )


# =========================================================
# 14. SAVE DEMONSTRATION OUTPUTS
# =========================================================

def _save_demo_outputs(
    pipeline,
    X_train,
    X_explain,
    output_dir,
):
    """Generate and save fictional explanation outputs."""

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    explanation, probabilities = explain_model(

        pipeline,

        X_train,

        X_explain,
    )

    model_name = get_model_name(
        pipeline
    )

    sim_ids = [

        "SIM_A",

        "SIM_B",

        "SIM_C",
    ]

    predictions = pd.DataFrame({

        "sim_id": sim_ids,

        "fraud_score": probabilities,

        "flagged": (
            probabilities >= DEFAULT_THRESHOLD
        ),
    })

    predictions.to_csv(

        output_dir / "demo_predictions.csv",

        index=False,
    )

    importance = calculate_global_importance(
        explanation
    )

    importance.to_csv(

        output_dir / "shap_feature_importance.csv",

        index=False,
    )

    # Explain the first fictional SIM.

    case = build_sim_explanation(

        explanation,

        probabilities,

        row_index=0,

        sim_id=sim_ids[0],

        threshold=DEFAULT_THRESHOLD,

        model_name=model_name,
    )

    with (

        output_dir / "sim_explanation.json"

    ).open(

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            case,

            file,

            indent=4,

            allow_nan=False,
        )

    save_shap_plots(

        explanation,

        output_dir=output_dir,

        row_index=0,
    )

    print(f"\n========== {model_name.upper()} ==========")

    print(
        "\nFictional predictions:"
    )

    print(
        predictions.to_string(
            index=False
        )
    )

    print(
        "\nGlobal feature importance:"
    )

    print(
        importance.to_string(
            index=False
        )
    )

    print(
        "\nSIM_A structured explanation:"
    )

    print(
        json.dumps(
            case,
            indent=4,
            allow_nan=False,
        )
    )

    print(
        f"\nSaved demonstration outputs to: {output_dir}"
    )

    return (
        explanation,
        probabilities,
    )


# =========================================================
# 15. LOGISTIC REGRESSION DEMONSTRATION
# =========================================================

def run_demo(
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Run the fictional Logistic Regression demo."""

    from src.models.baselines import (
        build_baseline_pipeline,
    )

    (
        X_train,
        y_train,
        X_explain,
    ) = make_demo_data()

    pipeline = build_baseline_pipeline(
        random_seed=RANDOM_SEED
    )

    pipeline.fit(

        X_train,

        y_train,
    )

    return _save_demo_outputs(

        pipeline,

        X_train,

        X_explain,

        output_dir,
    )


# =========================================================
# 16. TREE MODEL DEMONSTRATION
# =========================================================

def run_tree_demo(
    output_dir=DEFAULT_OUTPUT_DIR / "tree",
):
    """
    Run the fictional Histogram Gradient Boosting demo.
    """

    from src.models.pipeline import (
        build_model_pipeline,
    )

    (
        X_train,
        y_train,
        X_explain,
    ) = make_tree_demo_data()

    estimator = HistGradientBoostingClassifier(

        max_iter=40,

        max_depth=3,

        min_samples_leaf=5,

        random_state=RANDOM_SEED,

        early_stopping=False,
    )

    pipeline = build_model_pipeline(

        estimator,

        scale_numeric=False,
    )

    pipeline.fit(

        X_train,

        y_train,
    )

    return _save_demo_outputs(

        pipeline,

        X_train,

        X_explain,

        output_dir,
    )


# =========================================================
# 17. MAIN ENTRY POINT
# =========================================================

if __name__ == "__main__":

    print(
        "Voyager - SHAP Explainability Demonstration"
    )

    print(
        "WARNING: All demonstration data is fictional."
    )

    run_demo()

    run_tree_demo()

    print(
        "\nBoth SHAP demonstrations completed successfully."
    )
