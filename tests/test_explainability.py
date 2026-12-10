
"""
Voyager - SIM-Box Fraud Detection
SHAP Explainability Tests

Tests both supported model types:

1. Logistic Regression
2. Histogram Gradient Boosting

All training and explanation examples used
in these tests are fictional.

No real held-out FraudZen data is accessed.
"""

import json

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
)

from src.models.baselines import (
    build_baseline_pipeline,
)

from src.models.pipeline import (
    build_model_pipeline,
)

from src.evaluation.explainability import (

    explain_logistic_regression,

    explain_hist_gradient_boosting,

    explain_model,

    build_sim_explanation,

    build_tree_sim_explanation,

    calculate_global_importance,

    make_demo_data,

    make_tree_demo_data,
)


# =========================================================
# 1. LOGISTIC REGRESSION TEST FIXTURE
# =========================================================

@pytest.fixture(scope="module")
def logistic_shap_example():
    """
    Train a small fictional Logistic Regression
    model and generate SHAP explanations.
    """

    (
        X_train,
        y_train,
        X_explain,
    ) = make_demo_data()

    pipeline = build_baseline_pipeline(
        random_seed=42
    )

    pipeline.fit(

        X_train,

        y_train,
    )

    explanation, probabilities = (
        explain_logistic_regression(

            pipeline,

            X_train,

            X_explain,
        )
    )

    return (

        pipeline,

        X_train,

        X_explain,

        explanation,

        probabilities,
    )


# =========================================================
# LOGISTIC TEST 1: CORRECT OUTPUT SHAPE
# =========================================================

def test_shap_output_shape(
    logistic_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = logistic_shap_example

    assert explanation.values.shape == (
        3, 5
    )

    assert explanation.base_values.shape == (
        3,
    )

    assert probabilities.shape == (
        3,
    )

    assert list(
        explanation.feature_names
    ) == list(
        X_explain.columns
    )

    assert np.isfinite(
        explanation.values
    ).all()

    assert np.all(

        (probabilities >= 0)

        & (probabilities <= 1)
    )


# =========================================================
# LOGISTIC TEST 2: SHAP ADDITIVITY
# =========================================================

def test_shap_additivity(
    logistic_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = logistic_shap_example

    reconstructed_log_odds = (

        explanation.base_values

        + explanation.values.sum(axis=1)
    )

    np.testing.assert_allclose(

        reconstructed_log_odds,

        pipeline.decision_function(
            X_explain
        ),

        rtol=1e-4,

        atol=1e-5,
    )

    reconstructed_probabilities = expit(
        reconstructed_log_odds
    )

    np.testing.assert_allclose(

        reconstructed_probabilities,

        pipeline.predict_proba(
            X_explain
        )[:, 1],

        rtol=1e-4,

        atol=1e-5,
    )


# =========================================================
# LOGISTIC TEST 3: STRUCTURED EXPLANATION
# =========================================================

def test_structured_explanation(
    logistic_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = logistic_shap_example

    result = build_sim_explanation(

        explanation,

        probabilities,

        row_index=0,

        sim_id="SIM_A",

        threshold=0.5,
    )

    assert result["sim_id"] == (
        "SIM_A"
    )

    assert result["model_name"] == (
        "Logistic Regression"
    )

    assert result["fraud_score"] == (
        pytest.approx(
            probabilities[0]
        )
    )

    assert result["flagged"] == (
        probabilities[0] >= 0.5
    )

    assert result["threshold"] == (
        pytest.approx(0.5)
    )

    assert result["shap_unit"] == (
        "log_odds"
    )

    contributions = result[
        "feature_contributions"
    ]

    assert len(contributions) == 5

    magnitudes = [

        abs(item["shap_value"])

        for item in contributions
    ]

    assert magnitudes == sorted(

        magnitudes,

        reverse=True,
    )

    for item in contributions:

        value = item["shap_value"]

        if value > 0:

            assert item["direction"] == (
                "increases_risk"
            )

        elif value < 0:

            assert item["direction"] == (
                "decreases_risk"
            )

        else:

            assert item["direction"] == (
                "neutral"
            )

    # Confirm valid JSON serialization.

    json.dumps(

        result,

        allow_nan=False,
    )


# =========================================================
# LOGISTIC TEST 4: MISSING FEATURE VALUES
# =========================================================

def test_missing_feature_value(
    logistic_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = logistic_shap_example

    # The third fictional SIM has a missing
    # callback_share feature.

    assert pd.isna(
        explanation.data[2, 4]
    )

    assert np.isfinite(
        explanation.values[2]
    ).all()

    assert np.isfinite(
        probabilities[2]
    )

    result = build_sim_explanation(

        explanation,

        probabilities,

        row_index=2,

        sim_id="SIM_C",
    )

    callback = next(

        item

        for item in result[
            "feature_contributions"
        ]

        if item["feature"] == (
            "callback_share"
        )
    )

    # Original missing value must be JSON null.

    assert callback["value"] is None

    json.dumps(

        result,

        allow_nan=False,
    )


# =========================================================
# LOGISTIC TEST 5: GLOBAL IMPORTANCE
# =========================================================

def test_global_importance(
    logistic_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = logistic_shap_example

    importance = calculate_global_importance(
        explanation
    )

    assert len(importance) == 5

    assert set(importance["feature"]) == (
        set(X_explain.columns)
    )

    assert (
        importance["mean_abs_shap"] >= 0
    ).all()

    assert importance[
        "mean_abs_shap"
    ].is_monotonic_decreasing

    expected = pd.Series(

        np.abs(
            explanation.values
        ).mean(axis=0),

        index=explanation.feature_names,
    )

    actual = importance.set_index(

        "feature"

    )["mean_abs_shap"]

    np.testing.assert_allclose(

        actual.reindex(
            expected.index
        ).to_numpy(),

        expected.to_numpy(),
    )


# =========================================================
# 2. HISTOGRAM GRADIENT BOOSTING TEST FIXTURE
# =========================================================

@pytest.fixture(scope="module")
def tree_shap_example():
    """
    Train a fictional Histogram Gradient Boosting
    model and generate SHAP explanations.
    """

    (
        X_train,
        y_train,
        X_explain,
    ) = make_tree_demo_data()

    estimator = HistGradientBoostingClassifier(

        max_iter=40,

        max_depth=3,

        min_samples_leaf=5,

        random_state=42,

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

    explanation, probabilities = (
        explain_hist_gradient_boosting(

            pipeline,

            X_train,

            X_explain,
        )
    )

    return (

        pipeline,

        X_train,

        X_explain,

        explanation,

        probabilities,
    )


# =========================================================
# TREE TEST 1: CORRECT OUTPUT SHAPE
# =========================================================

def test_tree_shap_output_shape(
    tree_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = tree_shap_example

    assert explanation.values.shape == (
        3, 5
    )

    assert explanation.base_values.shape == (
        3,
    )

    assert probabilities.shape == (
        3,
    )

    assert list(
        explanation.feature_names
    ) == list(
        X_explain.columns
    )

    assert np.isfinite(
        explanation.values
    ).all()

    assert np.all(

        (probabilities >= 0)

        & (probabilities <= 1)
    )


# =========================================================
# TREE TEST 2: SHAP ADDITIVITY
# =========================================================

def test_tree_shap_additivity(
    tree_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = tree_shap_example

    reconstructed_log_odds = (

        explanation.base_values

        + explanation.values.sum(axis=1)
    )

    np.testing.assert_allclose(

        reconstructed_log_odds,

        pipeline.decision_function(
            X_explain
        ),

        rtol=1e-4,

        atol=1e-5,
    )

    reconstructed_probabilities = expit(
        reconstructed_log_odds
    )

    np.testing.assert_allclose(

        reconstructed_probabilities,

        pipeline.predict_proba(
            X_explain
        )[:, 1],

        rtol=1e-4,

        atol=1e-5,
    )


# =========================================================
# TREE TEST 3: STRUCTURED EXPLANATION
# =========================================================

def test_tree_structured_explanation(
    tree_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = tree_shap_example

    result = build_tree_sim_explanation(

        explanation,

        probabilities,

        row_index=0,

        sim_id="SIM_TREE_A",

        threshold=0.5,
    )

    assert result["sim_id"] == (
        "SIM_TREE_A"
    )

    assert result["model_name"] == (
        "Histogram Gradient Boosting"
    )

    assert result["fraud_score"] == (
        pytest.approx(
            probabilities[0]
        )
    )

    assert result["flagged"] == (
        probabilities[0] >= 0.5
    )

    assert result["threshold"] == (
        pytest.approx(0.5)
    )

    assert result["shap_unit"] == (
        "log_odds"
    )

    contributions = result[
        "feature_contributions"
    ]

    assert len(contributions) == 5

    magnitudes = [

        abs(item["shap_value"])

        for item in contributions
    ]

    assert magnitudes == sorted(

        magnitudes,

        reverse=True,
    )

    json.dumps(

        result,

        allow_nan=False,
    )

    # Verify shared global importance functionality.

    importance = calculate_global_importance(
        explanation
    )

    assert len(importance) == 5

    assert (
        importance["mean_abs_shap"] >= 0
    ).all()


# =========================================================
# TREE TEST 4: MISSING FEATURE VALUES
# =========================================================

def test_tree_shap_missing_feature_value(
    tree_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = tree_shap_example

    assert pd.isna(
        explanation.data[2, 4]
    )

    assert np.isfinite(
        explanation.values[2]
    ).all()

    assert np.isfinite(
        probabilities[2]
    )

    result = build_tree_sim_explanation(

        explanation,

        probabilities,

        row_index=2,

        sim_id="SIM_TREE_C",
    )

    callback = next(

        item

        for item in result[
            "feature_contributions"
        ]

        if item["feature"] == (
            "callback_share"
        )
    )

    assert callback["value"] is None

    json.dumps(

        result,

        allow_nan=False,
    )


# =========================================================
# TREE TEST 5: REJECT INCORRECT FEATURE SCHEMA
# =========================================================

def test_tree_shap_rejects_missing_feature(
    tree_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = tree_shap_example

    invalid_features = X_explain.drop(

        columns=["out_contacts"]
    )

    with pytest.raises(

        ValueError,

        match="feature mismatch",
    ):

        explain_hist_gradient_boosting(

            pipeline,

            X_train,

            invalid_features,
        )

    # Unexpected metadata must also be rejected.

    extra_features = X_explain.assign(

        is_fraud=1
    )

    with pytest.raises(

        ValueError,

        match="feature mismatch",
    ):

        explain_hist_gradient_boosting(

            pipeline,

            X_train,

            extra_features,
        )


# =========================================================
# TREE TEST 6: MODEL COMPATIBILITY AND DISPATCH
# =========================================================

def test_tree_shap_rejects_logistic_regression(
    tree_shap_example,
    logistic_shap_example,
):

    (
        pipeline,
        X_train,
        X_explain,
        explanation,
        probabilities,
    ) = tree_shap_example

    wrong_pipeline = build_model_pipeline(

        LogisticRegression(),

        scale_numeric=True,
    )

    with pytest.raises(

        TypeError,

        match="Expected HistGradientBoostingClassifier",
    ):

        explain_hist_gradient_boosting(

            wrong_pipeline,

            X_train,

            X_explain,
        )

    # Check automatic tree explainer selection.

    auto_explanation, auto_probabilities = (
        explain_model(

            pipeline,

            X_train,

            X_explain,
        )
    )

    np.testing.assert_allclose(

        auto_explanation.values,

        explanation.values,

        rtol=1e-4,

        atol=1e-5,
    )

    np.testing.assert_allclose(

        auto_probabilities,

        probabilities,
    )

    # Check automatic Logistic Regression selection.

    (
        linear_pipeline,
        linear_train,
        linear_explain,
        linear_shap,
        linear_probabilities,
    ) = logistic_shap_example

    auto_linear_shap, auto_linear_probabilities = (
        explain_model(

            linear_pipeline,

            linear_train,

            linear_explain,
        )
    )

    np.testing.assert_allclose(

        auto_linear_shap.values,

        linear_shap.values,

        rtol=1e-4,

        atol=1e-5,
    )

    np.testing.assert_allclose(

        auto_linear_probabilities,

        linear_probabilities,
    )
