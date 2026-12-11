
"""SHAP regression tests for optional boosted models.

All models are trained on fictional data.
No FraudZen test observations are accessed.
"""

import json

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit

from src.models.pipeline import build_model_pipeline

from src.evaluation.explainability import (
    explain_model,
    explain_xgboost,
    explain_catboost,
    get_model_name,
    build_sim_explanation,
    calculate_global_importance,
    make_tree_demo_data,
)

from src.evaluation.case_summary import (
    generate_case_summary,
)


@pytest.fixture(
    scope="module",
    params=["xgboost", "catboost"],
)
def boosted_example(request):

    model_name = request.param

    X_train, y_train, X_explain = (
        make_tree_demo_data()
    )

    if model_name == "xgboost":

        xgb = pytest.importorskip("xgboost")

        estimator = xgb.XGBClassifier(
            n_estimators=40,
            max_depth=3,
            learning_rate=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
        )

        expected_name = "XGBoost"

        direct_explainer = explain_xgboost

    else:

        cat = pytest.importorskip("catboost")

        estimator = cat.CatBoostClassifier(
            iterations=40,
            depth=3,
            learning_rate=0.1,
            loss_function="Logloss",
            random_seed=42,
            verbose=False,
            thread_count=2,
            allow_writing_files=False,
        )

        expected_name = "CatBoost"

        direct_explainer = explain_catboost

    pipeline = build_model_pipeline(
        estimator,
        scale_numeric=False,
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    explanation, probabilities = explain_model(
        pipeline,
        X_train,
        X_explain,
    )

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_explain": X_explain,
        "explanation": explanation,
        "probabilities": probabilities,
        "model_name": expected_name,
        "direct_explainer": direct_explainer,
    }


def test_boosted_shap_shape(boosted_example):

    case = boosted_example

    explanation = case["explanation"]

    X = case["X_explain"]

    assert explanation.values.shape == (
        len(X),
        len(X.columns),
    )

    assert explanation.base_values.shape == (
        len(X),
    )

    assert list(explanation.feature_names) == (
        list(X.columns)
    )

    assert np.isfinite(
        explanation.values
    ).all()

    assert np.isfinite(
        explanation.base_values
    ).all()

    assert get_model_name(
        case["pipeline"]
    ) == case["model_name"]


def test_boosted_shap_additivity(boosted_example):

    case = boosted_example

    explanation = case["explanation"]

    reconstructed = expit(
        explanation.base_values
        + explanation.values.sum(axis=1)
    )

    actual = case["pipeline"].predict_proba(
        case["X_explain"]
    )[:, 1]

    np.testing.assert_allclose(
        reconstructed,
        actual,
        rtol=1e-4,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        case["probabilities"],
        actual,
        rtol=1e-4,
        atol=1e-5,
    )


def test_boosted_structured_summary(boosted_example):

    case = boosted_example

    structured = build_sim_explanation(
        case["explanation"],
        case["probabilities"],
        row_index=0,
        sim_id="FICTIONAL_SIM",
        threshold=0.5,
        model_name=case["model_name"],
    )

    assert structured["shap_unit"] == "log_odds"

    assert structured["model_name"] == (
        case["model_name"]
    )

    json.dumps(
        structured,
        allow_nan=False,
    )

    summary = generate_case_summary(
        structured
    )

    assert summary["review_status"] == (
        "pending_review"
    )

    assert summary["generation_method"] == (
        "deterministic"
    )

    assert summary["fraud_score"] == pytest.approx(
        case["probabilities"][0]
    )


def test_boosted_missing_value_and_importance(
    boosted_example,
):

    case = boosted_example

    explanation = case["explanation"]

    missing_positions = np.argwhere(
        pd.isna(
            case["X_explain"].to_numpy()
        )
    )

    assert len(missing_positions) > 0

    row, col = missing_positions[0]

    assert np.isnan(
        explanation.data[row, col]
    )

    structured = build_sim_explanation(
        explanation,
        case["probabilities"],
        row_index=int(row),
        sim_id="MISSING_VALUE_SIM",
        model_name=case["model_name"],
    )

    feature = explanation.feature_names[col]

    matching = next(
        item
        for item in structured[
            "feature_contributions"
        ]
        if item["feature"] == feature
    )

    assert matching["value"] is None

    importance = calculate_global_importance(
        explanation
    )

    assert len(importance) == len(
        explanation.feature_names
    )

    assert importance[
        "mean_abs_shap"
    ].is_monotonic_decreasing


def test_boosted_rejects_invalid_features(
    boosted_example,
):

    case = boosted_example

    X = case["X_explain"]

    invalid = X.drop(
        columns=[X.columns[0]]
    )

    with pytest.raises(
        ValueError,
        match="feature mismatch",
    ):

        case["direct_explainer"](
            case["pipeline"],
            case["X_train"],
            invalid,
        )

    with pytest.raises(
        ValueError,
        match="feature mismatch",
    ):

        case["direct_explainer"](
            case["pipeline"],
            case["X_train"],
            X.assign(is_fraud=1),
        )


def test_boosted_preserves_feature_order(
    boosted_example,
):

    case = boosted_example

    X = case["X_explain"]

    reversed_columns = list(
        reversed(X.columns)
    )

    explanation, probabilities = (
        case["direct_explainer"](
            case["pipeline"],
            case["X_train"][reversed_columns],
            X[reversed_columns],
        )
    )

    assert explanation.feature_names == list(
        X.columns
    )

    np.testing.assert_allclose(
        probabilities,
        case["probabilities"],
        rtol=1e-4,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        explanation.values,
        case["explanation"].values,
        rtol=1e-4,
        atol=1e-5,
    )
