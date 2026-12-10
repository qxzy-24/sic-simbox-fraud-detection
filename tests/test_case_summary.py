
"""
Voyager - Case Summary Tests

Tests deterministic and LLM-assisted summaries,
evidence validation, fallback behavior,
and analyst approval.

No real LLM service is called.
No API key or internet connection is required.
"""

import json
import math

import pytest

from src.evaluation.case_summary import (
    generate_case_summary,
    review_summary,
    get_approved_summary,
)


# =========================================================
# TEST FIXTURE
# =========================================================

@pytest.fixture
def example_explanation():
    """
    A fictional, mathematically consistent
    structured SHAP explanation.
    """

    contributions = [
        {
            "feature": "callback_share",
            "value": 0.01,
            "shap_value": 1.4,
            "direction": "increases_risk",
        },
        {
            "feature": "call_count",
            "value": 95.0,
            "shap_value": 1.1,
            "direction": "increases_risk",
        },
        {
            "feature": "out_contacts",
            "value": 72.0,
            "shap_value": 0.7,
            "direction": "increases_risk",
        },
        {
            "feature": "unique_cells",
            "value": 3.0,
            "shap_value": -0.3,
            "direction": "decreases_risk",
        },
        {
            "feature": "mean_duration_sec",
            "value": 32.0,
            "shap_value": 0.0,
            "direction": "neutral",
        },
    ]

    base_value = -0.5

    raw_prediction = (
        base_value
        + sum(
            item["shap_value"]
            for item in contributions
        )
    )

    probability = 1.0 / (
        1.0 + math.exp(-raw_prediction)
    )

    return {
        "sim_id": "SIM_TEST",
        "run_id": "Run_A",
        "window_hours": 6,
        "model_name": "Histogram Gradient Boosting",
        "fraud_score": probability,
        "threshold": 0.5,
        "flagged": True,
        "base_value": base_value,
        "shap_unit": "log_odds",
        "feature_contributions": contributions,
    }


# =========================================================
# TEST 1: DETERMINISTIC FLAGGED SUMMARY
# =========================================================

def test_deterministic_flagged_summary(
    example_explanation,
):

    result = generate_case_summary(
        example_explanation
    )

    assert result["generation_method"] == (
        "deterministic"
    )

    assert result["review_status"] == (
        "pending_review"
    )

    assert result["flagged"] is True

    assert result["sim_id"] == "SIM_TEST"

    assert result["run_id"] == "Run_A"

    assert result["window_hours"] == 6

    assert result["fraud_score"] == (
        pytest.approx(
            example_explanation["fraud_score"]
        )
    )

    text = result["summary_text"]

    assert "was flagged" in text
    assert "91.68%" in text
    assert "1%" in text
    assert "95" in text
    assert "72" in text

    assert (
        "does not establish that the SIM committed fraud"
        in text
    )


# =========================================================
# TEST 2: BELOW-THRESHOLD SUMMARY
# =========================================================

def test_not_flagged_summary(
    example_explanation,
):

    example_explanation["threshold"] = 0.95

    example_explanation["flagged"] = False

    result = generate_case_summary(
        example_explanation
    )

    assert result["flagged"] is False

    text = result["summary_text"]

    assert "was not flagged" in text

    assert "below" in text

    assert (
        "does not rule out fraudulent activity"
        in text
    )


# =========================================================
# TEST 3: POSITIVE, NEGATIVE AND NEUTRAL EVIDENCE
# =========================================================

def test_evidence_selection(
    example_explanation,
):

    result = generate_case_summary(
        example_explanation
    )

    evidence = result["selected_evidence"]

    features = {
        item["feature"]
        for item in evidence
    }

    assert len(evidence) == 4

    assert features == {
        "callback_share",
        "call_count",
        "out_contacts",
        "unique_cells",
    }

    # Neutral contributions should not be presented
    # as reasons for a particular prediction.

    assert "mean_duration_sec" not in features

    negative = [
        item for item in evidence
        if item["shap_value"] < 0
    ]

    assert len(negative) == 1

    assert negative[0]["feature"] == (
        "unique_cells"
    )

    assert (
        "Factors decreasing the model score"
        in result["summary_text"]
    )


# =========================================================
# TEST 4: MISSING FEATURE VALUES
# =========================================================

def test_missing_feature_value(
    example_explanation,
):

    example_explanation[
        "feature_contributions"
    ][0]["value"] = None

    result = generate_case_summary(
        example_explanation
    )

    callback = next(
        item
        for item in result["selected_evidence"]
        if item["feature"] == "callback_share"
    )

    assert callback["value"] is None

    assert callback["display_value"] == (
        "unavailable"
    )

    assert (
        "original value was unavailable"
        in result["summary_text"]
    )

    # Missing values must not be invented or
    # replaced with zero in the analyst explanation.

    json.dumps(
        result,
        allow_nan=False,
    )


# =========================================================
# TEST 5: JSON SERIALIZATION
# =========================================================

def test_summary_is_json_serializable(
    example_explanation,
):

    result = generate_case_summary(
        example_explanation
    )

    encoded = json.dumps(
        result,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded == result

    assert decoded["reviewed_by"] is None

    assert decoded["reviewed_at"] is None


# =========================================================
# TEST 6: VALID LLM-ASSISTED GENERATION
# =========================================================

def test_valid_llm_assisted_summary(
    example_explanation,
):

    received_prompts = []

    def mock_llm(prompt):

        received_prompts.append(prompt)

        return json.dumps({
            "positive": ["E1", "E3"],
            "negative": ["E4"],
            "style": "structured",
        })

    result = generate_case_summary(
        example_explanation,
        llm=mock_llm,
    )

    assert result["generation_method"] == (
        "llm_assisted"
    )

    assert result["generation_warning"] is None

    assert len(received_prompts) == 1

    # Case identifiers are not sent to the LLM.

    assert "SIM_TEST" not in received_prompts[0]

    assert "Run_A" not in received_prompts[0]

    selected = {
        item["evidence_id"]
        for item in result["selected_evidence"]
    }

    assert selected == {
        "E1", "E3", "E4"
    }

    assert result["review_status"] == (
        "pending_review"
    )

    assert "\n\n" in result["summary_text"]


# =========================================================
# TEST 7: INVENTED LLM EVIDENCE IS REJECTED
# =========================================================

def test_invalid_llm_evidence_uses_fallback(
    example_explanation,
):

    def mock_llm(prompt):

        return {
            "positive": ["E1", "E999"],
            "negative": ["E4"],
            "style": "brief",
        }

    result = generate_case_summary(
        example_explanation,
        llm=mock_llm,
    )

    assert result["generation_method"] == (
        "deterministic_fallback"
    )

    assert result["generation_warning"] is not None

    assert len(
        result["selected_evidence"]
    ) == 4

    assert all(
        item["evidence_id"] != "E999"
        for item in result["selected_evidence"]
    )

    # A model must not introduce free-text claims
    # outside the permitted response structure.

    def invented_claim(prompt):

        return {
            "positive": ["E1"],
            "negative": ["E4"],
            "style": "brief",
            "claim": "This SIM has committed fraud.",
        }

    result = generate_case_summary(
        example_explanation,
        llm=invented_claim,
    )

    assert result["generation_method"] == (
        "deterministic_fallback"
    )

    assert (
        "This SIM has committed fraud."
        not in result["summary_text"]
    )


# =========================================================
# TEST 8: LLM PROVIDER FAILURE
# =========================================================

def test_llm_failure_uses_fallback(
    example_explanation,
):

    def unavailable_llm(prompt):

        raise RuntimeError(
            "Provider unavailable."
        )

    result = generate_case_summary(
        example_explanation,
        llm=unavailable_llm,
    )

    assert result["generation_method"] == (
        "deterministic_fallback"
    )

    assert result["generation_warning"] is not None

    assert result["review_status"] == (
        "pending_review"
    )

    # Provider error messages should not be
    # inserted into the case summary.

    assert (
        "Provider unavailable."
        not in result["summary_text"]
    )


# =========================================================
# TEST 9: INCONSISTENT MODEL SCORE
# =========================================================

def test_inconsistent_shap_score_is_rejected(
    example_explanation,
):

    example_explanation["fraud_score"] = 0.99

    with pytest.raises(
        ValueError,
        match="do not reconstruct",
    ):

        generate_case_summary(
            example_explanation
        )


# =========================================================
# TEST 10: ANALYST APPROVAL
# =========================================================

def test_analyst_approval(
    example_explanation,
):

    draft = generate_case_summary(
        example_explanation
    )

    approved = review_summary(
        draft,
        decision="approved",
        reviewer="Analyst_1",
        notes="Explanation reviewed.",
    )

    assert approved["review_status"] == (
        "approved"
    )

    assert approved["reviewed_by"] == (
        "Analyst_1"
    )

    assert approved["reviewed_at"] is not None

    assert approved["review_notes"] == (
        "Explanation reviewed."
    )

    # Reviewing a summary does not change
    # the underlying model prediction.

    assert approved["fraud_score"] == (
        draft["fraud_score"]
    )

    assert approved["flagged"] == (
        draft["flagged"]
    )

    # Original draft remains unchanged.

    assert draft["review_status"] == (
        "pending_review"
    )

    assert get_approved_summary(
        approved
    ) == draft["summary_text"]


# =========================================================
# TEST 11: ANALYST REJECTION
# =========================================================

def test_analyst_rejection(
    example_explanation,
):

    draft = generate_case_summary(
        example_explanation
    )

    rejected = review_summary(
        draft,
        decision="rejected",
        reviewer="Analyst_2",
        notes="More context is required.",
    )

    assert rejected["review_status"] == (
        "rejected"
    )

    assert rejected["review_notes"] == (
        "More context is required."
    )

    with pytest.raises(
        ValueError,
        match="approved before reporting",
    ):

        get_approved_summary(rejected)


# =========================================================
# TEST 12: REVIEW SAFEGUARDS
# =========================================================

def test_review_safeguards(
    example_explanation,
):

    draft = generate_case_summary(
        example_explanation
    )

    # Pending summaries cannot be exported
    # as approved report text.

    with pytest.raises(
        ValueError,
        match="approved before reporting",
    ):

        get_approved_summary(draft)

    # Every review requires a reviewer identity.

    with pytest.raises(
        ValueError,
        match="reviewer",
    ):

        review_summary(
            draft,
            decision="approved",
            reviewer="",
        )

    # Rejection requires a reason.

    with pytest.raises(
        ValueError,
        match="require review notes",
    ):

        review_summary(
            draft,
            decision="rejected",
            reviewer="Analyst_1",
        )

    approved = review_summary(
        draft,
        decision="approved",
        reviewer="Analyst_1",
    )

    # A completed review cannot be silently replaced.

    with pytest.raises(
        ValueError,
        match="Only pending summaries",
    ):

        review_summary(
            approved,
            decision="rejected",
            reviewer="Analyst_2",
            notes="Attempted second review.",
        )
