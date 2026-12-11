
# H3 - Live LLM Integration and Analyst Review

## 1. Experiment Information

- Project: Voyager - AI Detection of SIM-Box Fraud
- Responsible member: Hamzah Shammout
- Role: Evaluation and Explainable AI Specialist
- Date: December 11, 2026
- Provider: OpenRouter
- Model: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free
- Status: Live integration successfully demonstrated

## 2. Objective

Connect a real large language model to Voyager's
SHAP-based case-summary generator while preserving
factual accuracy, evidence validation and human review.

The LLM assists with evidence selection and organization.
The verified deterministic renderer produces the final
case-summary narrative.

The LLM is not responsible for fraud classification
or confirming fraudulent activity.

## 3. Implementation

The OpenRouter adapter is implemented in:

    src/evaluation/llm_client.py

It integrates with:

    src/evaluation/case_summary.py

Example:

    from src.evaluation.llm_client import OpenRouterClient
    from src.evaluation.case_summary import generate_case_summary

    client = OpenRouterClient()

    summary = generate_case_summary(
        explanation,
        llm=client,
    )

The adapter supports:

- Environment-based API credentials.
- Configurable model selection.
- Structured JSON responses.
- Request timeouts.
- HTTP error handling.
- Invalid-response detection.
- Provider model and token-usage metadata.

## 4. Configuration

Required environment variable:

    OPENROUTER_API_KEY

Optional environment variable:

    OPENROUTER_MODEL

The API key must never be committed to Git,
included in reports or exposed to dashboard users.

The model used in this experiment was:

    nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free

Provider availability, pricing and request limits
may change.

## 5. Evidence Safeguards

The LLM receives structured behavioral evidence
rather than raw telecommunications records.

Subscriber identifiers, simulation identifiers
and ground-truth fraud labels are omitted from
the external prompt.

The LLM may select existing evidence identifiers
and an approved presentation style.

The case-summary generator verifies:

- Evidence identifiers exist.
- Contribution directions are correct.
- Strongest available contributions are retained.
- Selection limits are respected.
- Duplicate evidence is rejected.
- Unsupported response fields are rejected.
- SHAP contributions reconstruct the model score.

Invalid LLM responses and provider failures trigger
a deterministic fallback.

The resulting narrative uses verified feature values
and contribution directions.

## 6. Live Demonstration

A fictional SHAP explanation was used to verify
the complete LLM-assisted generation workflow.

This demonstration does not represent a prediction
from an actual fitted XGBoost model.

### 6.1 Fictional Model Evidence

| Feature | Value | SHAP contribution |
|---|---:|---:|
| Internet data volume | 50,000 | +2.0 |
| Recorded call count | 10 | +1.0 |
| Distinct cell towers | 3 | -0.5 |

SHAP base value: -1.0

Reconstructed log-odds:

    -1.0 + 2.0 + 1.0 - 0.5 = 1.5

Reconstructed fraud score:

    sigmoid(1.5) = 81.7574%

Decision threshold: 50%.

### 6.2 Live API Results

| Metric | Result |
|---|---|
| API authentication | HTTP 200 |
| Response generation | Successful |
| Requested model | NVIDIA Nemotron |
| Actual model | NVIDIA Nemotron |
| Generation method | llm_assisted |
| Generation warning | None |
| Prompt tokens | 608 |
| Completion tokens | 523 |
| Total tokens | 1,131 |
| Reported API cost | $0.00 |
| Initial review status | pending_review |

No deterministic fallback was required.

## 7. Analyst Approval

The generated draft was initially assigned
the pending_review status.

An attempt to retrieve the approved summary
before analyst review was correctly rejected.

The demonstration was subsequently approved
using the existing analyst-review function.

- Reviewer: Hamzah Shammout
- Review status: approved
- Review time: 2026-12-11T17:57:07.882369+00:00
- Notes: Fictional demonstration reviewed.
  Selected evidence matches the supplied SHAP contributions.

The approval operation preserved the original
fraud score and classification.

The original draft remained unchanged.

Analyst approval confirms the summary has been
reviewed, not that fraud has been established.

## 8. Automated Verification

| Test suite | Result |
|---|---:|
| OpenRouter adapter tests | 14 passed |
| Combined summary and LLM tests | 26 passed |
| Complete project test suite | 148 passed |
| Failed tests | 0 |

All automated tests use mocked API responses.

The automated tests do not require external
network access or valid API credentials.

The live demonstration was executed separately
using the real OpenRouter API.

## 9. Generated Artifacts

Local demonstration files:

    data/processed/llm_demo/live_case_summary.json

    data/processed/llm_demo/approved_case_summary.json

These generated artifacts remain outside Git.

## 10. Limitations

The current LLM integration selects and organizes
verified evidence rather than generating unrestricted
analyst narratives.

The live demonstration uses fictional evidence.

Final case summaries must be generated from the
selected model's actual SHAP explanations.

The current review functions provide application-level
approval safeguards. Persistent storage and reviewer
authentication require API/dashboard integration.

External LLM providers may impose request limits,
change model availability or experience outages.

Deterministic fallback remains available.

## 11. Conclusion

Live LLM-assisted case-summary generation and
analyst review were successfully demonstrated.

The implementation preserves verified numerical
evidence, supports safe failure handling, and
requires human approval before approved-summary
retrieval.

The component is ready for integration with the
final fraud model and dashboard, subject to the
documented limitations.
