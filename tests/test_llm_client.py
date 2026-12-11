
"""Tests for the OpenRouter case-summary adapter.

All HTTP requests are mocked.
No API credentials or network access are required.
"""

import json
import math
from unittest.mock import Mock

import pytest
import requests

from src.evaluation.case_summary import (
    generate_case_summary,
    get_approved_summary,
)

from src.evaluation.llm_client import (
    OpenRouterClient,
    LLMClientError,
)


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        "OPENROUTER_API_KEY",
        "mock-test-key",
    )

    return OpenRouterClient(
        model="test-model"
    )


@pytest.fixture
def explanation():

    return {
        "sim_id": "PRIVATE_SIM_TEST",
        "run_id": "PRIVATE_RUN_TEST",
        "window_hours": 6,
        "model_name": "XGBoost",
        "fraud_score": (
            1 / (1 + math.exp(-1.5))
        ),
        "threshold": 0.5,
        "flagged": True,
        "base_value": -1.0,
        "shap_unit": "log_odds",
        "feature_contributions": [
            {
                "feature": "data_volume",
                "value": 50000.0,
                "shap_value": 2.0,
                "direction": "increases_risk",
            },
            {
                "feature": "call_count",
                "value": 10.0,
                "shap_value": 1.0,
                "direction": "increases_risk",
            },
            {
                "feature": "unique_cells",
                "value": 3.0,
                "shap_value": -0.5,
                "direction": "decreases_risk",
            },
        ],
    }


def mock_response(
    content,
    status=200,
    finish_reason="stop",
):

    response = Mock()

    response.status_code = status

    response.json.return_value = {
        "model": "test-model",
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {
                    "content": content,
                },
            },
        ],
        "usage": {
            "total_tokens": 100,
            "cost": 0,
        },
    }

    return response


def valid_plan():

    return {
        "positive": ["E1", "E2"],
        "negative": ["E3"],
        "style": "structured",
    }


def test_valid_json_response(client, monkeypatch):

    post = Mock(
        return_value=mock_response(
            json.dumps(valid_plan())
        )
    )

    monkeypatch.setattr(requests, "post", post)

    result = client("Select evidence.")

    assert result == valid_plan()

    assert client.last_model == "test-model"

    assert client.last_usage["cost"] == 0

    request = post.call_args.kwargs

    assert request["json"]["model"] == "test-model"

    assert request["headers"]["Authorization"] == (
        "Bearer mock-test-key"
    )


def test_fenced_json_is_supported(
    client, monkeypatch
):

    content = (
        "```json\n"
        + json.dumps(valid_plan())
        + "\n```"
    )

    monkeypatch.setattr(
        requests,
        "post",
        Mock(return_value=mock_response(content)),
    )

    assert client("Select evidence.") == valid_plan()


def test_missing_api_key(client, monkeypatch):

    monkeypatch.delenv(
        "OPENROUTER_API_KEY",
        raising=False,
    )

    post = Mock()

    monkeypatch.setattr(requests, "post", post)

    with pytest.raises(
        LLMClientError,
        match="not configured",
    ):
        client("Select evidence.")

    post.assert_not_called()


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_http_errors(client, monkeypatch, status):

    monkeypatch.setattr(
        requests,
        "post",
        Mock(
            return_value=mock_response(
                "",
                status=status,
            )
        ),
    )

    with pytest.raises(
        LLMClientError,
        match=f"HTTP {status}",
    ):
        client("Select evidence.")


def test_timeout(client, monkeypatch):

    monkeypatch.setattr(
        requests,
        "post",
        Mock(side_effect=requests.Timeout),
    )

    with pytest.raises(
        LLMClientError,
        match="timed out",
    ):
        client("Select evidence.")


def test_invalid_json(client, monkeypatch):

    monkeypatch.setattr(
        requests,
        "post",
        Mock(
            return_value=mock_response(
                "This is not JSON."
            )
        ),
    )

    with pytest.raises(
        LLMClientError,
        match="not valid JSON",
    ):
        client("Select evidence.")


def test_empty_response(client, monkeypatch):

    monkeypatch.setattr(
        requests,
        "post",
        Mock(return_value=mock_response("")),
    )

    with pytest.raises(
        LLMClientError,
        match="empty response",
    ):
        client("Select evidence.")


def test_truncated_response(client, monkeypatch):

    monkeypatch.setattr(
        requests,
        "post",
        Mock(
            return_value=mock_response(
                '{"positive":',
                finish_reason="length",
            )
        ),
    )

    with pytest.raises(
        LLMClientError,
        match="did not complete",
    ):
        client("Select evidence.")


def test_case_summary_integration(
    client, explanation, monkeypatch
):

    post = Mock(
        return_value=mock_response(
            json.dumps(valid_plan())
        )
    )

    monkeypatch.setattr(requests, "post", post)

    result = generate_case_summary(
        explanation,
        llm=client,
    )

    assert result["generation_method"] == "llm_assisted"

    assert result["generation_warning"] is None

    assert result["review_status"] == "pending_review"

    sent = json.dumps(
        post.call_args.kwargs["json"]
    )

    # Subscriber and simulation identifiers
    # must not be transmitted externally.

    assert "PRIVATE_SIM_TEST" not in sent
    assert "PRIVATE_RUN_TEST" not in sent

    with pytest.raises(
        ValueError,
        match="approved before reporting",
    ):
        get_approved_summary(result)


def test_invalid_evidence_uses_fallback(
    client, explanation, monkeypatch
):

    invalid_plan = {
        "positive": ["E999"],
        "negative": ["E3"],
        "style": "brief",
    }

    monkeypatch.setattr(
        requests,
        "post",
        Mock(
            return_value=mock_response(
                json.dumps(invalid_plan)
            )
        ),
    )

    result = generate_case_summary(
        explanation,
        llm=client,
    )

    assert result["generation_method"] == (
        "deterministic_fallback"
    )

    assert result["generation_warning"] is not None

    assert result["review_status"] == "pending_review"


def test_api_failure_uses_fallback(
    client, explanation, monkeypatch
):

    monkeypatch.setattr(
        requests,
        "post",
        Mock(
            return_value=mock_response(
                "",
                status=429,
            )
        ),
    )

    result = generate_case_summary(
        explanation,
        llm=client,
    )

    assert result["generation_method"] == (
        "deterministic_fallback"
    )

    assert result["generation_warning"] is not None

    assert result["review_status"] == "pending_review"
