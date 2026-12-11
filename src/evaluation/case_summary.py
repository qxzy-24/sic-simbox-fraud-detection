
"""
Voyager - SIM-Box Fraud Detection
Case Summary Generation and Analyst Review

Role 5: Evaluation & XAI Specialist

PURPOSE
-------
Convert structured SHAP explanations into readable
case summaries for telecom fraud analysts.

SUPPORTED GENERATION MODES
--------------------------
1. Deterministic template-based summaries.
2. Optional LLM-assisted evidence selection.

LLM SAFEGUARDS
--------------
The LLM may select and organize verified evidence.
It cannot introduce new features, numerical values,
or unsupported claims into the rendered summary.

ANALYST REVIEW
--------------
Every generated summary starts as pending_review.

An analyst may approve or reject the summary.

Approving a summary does NOT confirm fraud.

This module does not train models, modify predictions,
or automatically confirm fraudulent activity.
"""

import argparse
import json
import math

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


# =========================================================
# 1. CONFIGURATION
# =========================================================

DEFAULT_MAX_POSITIVE = 3
DEFAULT_MAX_NEGATIVE = 2

DEFAULT_EXPLANATION_PATH = Path(
    "data/processed/shap_demo/sim_explanation.json"
)

FEATURE_LABELS = {
    "call_count": "recorded call count",
    "out_calls": "outgoing call count",
    "in_calls": "incoming call count",
    "out_in_ratio": "outgoing share of calls",
    "total_duration_sec": "total call duration",
    "mean_duration_sec": "mean call duration",
    "night_calls": "night-time call count",
    "night_call_share": "night-time call share",
    "mean_inter_call_sec": "mean time between calls",
    "unique_cells": "distinct cell towers",
    "cell_switches": "cell tower switches",
    "out_contacts": "distinct outgoing contacts",
    "in_contacts": "distinct incoming contacts",
    "contacts": "distinct contacts",
    "callback_share": "callback share",
    "data_volume": "internet data volume",

    # Compatibility with the fictional SHAP demo.
    "call_count_24h": "recorded call count",
    "mean_duration_24h": "mean call duration",
    "unique_cells_24h": "distinct cell towers",
}

RATIO_FEATURES = {
    "out_in_ratio",
    "night_call_share",
    "callback_share",
}

DURATION_FEATURES = {
    "total_duration_sec",
    "mean_duration_sec",
    "mean_inter_call_sec",
    "mean_duration_24h",
}

REVIEW_STATUSES = {
    "pending_review",
    "approved",
    "rejected",
}

DISCLAIMER = (
    "This summary explains the model's prediction. "
    "It does not establish that the SIM committed fraud."
)


# =========================================================
# 2. GENERAL HELPERS
# =========================================================

def utc_now():
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat()


def sigmoid(value):
    """Numerically stable logistic sigmoid."""

    if value >= 0:
        return 1.0 / (
            1.0 + math.exp(-value)
        )

    exp_value = math.exp(value)

    return exp_value / (
        1.0 + exp_value
    )


def finite_number(value, name):
    """Validate a finite numerical value."""

    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be numerical."
        )

    try:
        number = float(value)

    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be numerical."
        ) from None

    if not math.isfinite(number):
        raise ValueError(
            f"{name} must be finite."
        )

    return number


def required_text(value, name):
    """Validate a nonempty string."""

    if (
        not isinstance(value, str)
        or not value.strip()
    ):
        raise ValueError(
            f"{name} must be a nonempty string."
        )

    return value.strip()


# =========================================================
# 3. VALIDATE STRUCTURED SHAP EXPLANATIONS
# =========================================================

def validate_explanation(explanation):
    """
    Validate the JSON-compatible explanation produced
    by explainability.py.

    Confirm that:
    - Fraud score and threshold are valid.
    - Flag status agrees with the threshold.
    - Feature contributions are finite.
    - Feature names are recognized.
    - Contribution directions are consistent.
    - SHAP contributions reconstruct the fraud score.

    Returns a normalized copy of the explanation.
    """

    if not isinstance(explanation, dict):
        raise TypeError(
            "Explanation must be a dictionary."
        )

    required = {
        "sim_id",
        "model_name",
        "fraud_score",
        "threshold",
        "flagged",
        "base_value",
        "shap_unit",
        "feature_contributions",
    }

    missing = required - set(explanation)

    if missing:
        raise ValueError(
            f"Missing explanation fields: "
            f"{sorted(missing)}"
        )

    sim_id = required_text(
        explanation["sim_id"],
        "sim_id",
    )

    model_name = required_text(
        explanation["model_name"],
        "model_name",
    )

    score = finite_number(
        explanation["fraud_score"],
        "fraud_score",
    )

    threshold = finite_number(
        explanation["threshold"],
        "threshold",
    )

    base_value = finite_number(
        explanation["base_value"],
        "base_value",
    )

    if not 0 <= score <= 1:
        raise ValueError(
            "Fraud score must be between 0 and 1."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    flagged = explanation["flagged"]

    if not isinstance(flagged, bool):
        raise ValueError(
            "Flagged must be a Boolean value."
        )

    if flagged != (score >= threshold):
        raise ValueError(
            "Flag status disagrees with threshold."
        )

    if explanation["shap_unit"] != "log_odds":
        raise ValueError(
            "Expected SHAP contributions in log_odds."
        )

    contributions = explanation[
        "feature_contributions"
    ]

    if (
        not isinstance(contributions, list)
        or not contributions
    ):
        raise ValueError(
            "Feature contributions must be "
            "a nonempty list."
        )

    normalized = []
    seen_features = set()

    for item in contributions:

        if not isinstance(item, dict):
            raise ValueError(
                "Invalid feature contribution."
            )

        required_fields = {
            "feature",
            "value",
            "shap_value",
            "direction",
        }

        if not required_fields.issubset(item):
            raise ValueError(
                "Missing feature contribution fields."
            )

        feature = required_text(
            item["feature"],
            "feature",
        )

        if feature not in FEATURE_LABELS:
            raise ValueError(
                f"Unrecognized feature: {feature}"
            )

        if feature in seen_features:
            raise ValueError(
                f"Duplicate feature: {feature}"
            )

        seen_features.add(feature)

        raw_value = item["value"]

        if raw_value is not None:

            raw_value = finite_number(
                raw_value,
                f"{feature} value",
            )

            if (
                feature in RATIO_FEATURES
                and not 0 <= raw_value <= 1
            ):
                raise ValueError(
                    f"{feature} must be between 0 and 1."
                )

        shap_value = finite_number(
            item["shap_value"],
            f"{feature} SHAP value",
        )

        if shap_value > 0:
            expected_direction = "increases_risk"

        elif shap_value < 0:
            expected_direction = "decreases_risk"

        else:
            expected_direction = "neutral"

        if item["direction"] != expected_direction:
            raise ValueError(
                f"Inconsistent contribution direction "
                f"for {feature}."
            )

        normalized.append({
            "feature": feature,
            "value": raw_value,
            "shap_value": shap_value,
            "direction": expected_direction,
        })

    # Verify mathematical consistency with the
    # original model prediction.

    reconstructed_score = sigmoid(
        base_value + math.fsum(
            item["shap_value"]
            for item in normalized
        )
    )

    if not math.isclose(
        reconstructed_score,
        score,
        rel_tol=1e-4,
        abs_tol=1e-5,
    ):
        raise ValueError(
            "SHAP contributions do not reconstruct "
            "the supplied fraud score."
        )

    normalized.sort(
        key=lambda item: abs(
            item["shap_value"]
        ),
        reverse=True,
    )

    result = {
        "sim_id": sim_id,
        "model_name": model_name,
        "fraud_score": score,
        "threshold": threshold,
        "flagged": flagged,
        "base_value": base_value,
        "shap_unit": "log_odds",
        "feature_contributions": normalized,
    }

    # Optional case identifiers for real integration.
    # Do not invent them when they are unavailable.

    if "run_id" in explanation:
        result["run_id"] = required_text(
            explanation["run_id"],
            "run_id",
        )

    if "window_hours" in explanation:

        hours = finite_number(
            explanation["window_hours"],
            "window_hours",
        )

        if hours not in (1, 6, 24):
            raise ValueError(
                "Unsupported observation window."
            )

        result["window_hours"] = int(hours)

    return result


# =========================================================
# 4. FORMAT BEHAVIORAL FEATURE VALUES
# =========================================================

def format_feature_value(feature, value):
    """
    Convert technical feature values into
    analyst-friendly representations.

    Ratios become percentages.
    Duration values include seconds.
    Missing values remain explicitly missing.
    """

    if value is None:
        return "unavailable"

    if feature in RATIO_FEATURES:
        return f"{100 * value:.6g}%"

    if feature in DURATION_FEATURES:
        return f"{value:.6g} seconds"

    return f"{value:.6g}"


def format_evidence(item):
    """
    Generate one verified evidence sentence.

    Do not describe a value as unusually high or low
    unless a suitable reference distribution exists.
    """

    feature = item["feature"]

    label = FEATURE_LABELS[feature]

    value = format_feature_value(
        feature,
        item["value"],
    )

    if item["shap_value"] > 0:
        effect = "increased"

    elif item["shap_value"] < 0:
        effect = "decreased"

    else:
        effect = "did not change"

    sentence = (
        f"{label.capitalize()} ({value}) "
        f"{effect} the model score relative "
        f"to its SHAP reference prediction."
    )

    if item["value"] is None:

        sentence += (
            " The original value was unavailable; "
            "the contribution reflects the model's "
            "handling of that missing input."
        )

    return sentence


# =========================================================
# 5. BUILD VERIFIED EVIDENCE
# =========================================================

def build_evidence(explanation):
    """
    Convert validated SHAP contributions into
    identifiable evidence items.

    Each item receives an evidence ID.

    Neutral contributions are excluded from the
    summary evidence because they did not influence
    this particular prediction.
    """

    evidence = []

    for item in explanation[
        "feature_contributions"
    ]:

        if item["shap_value"] == 0:
            continue

        evidence.append({
            "evidence_id": f"E{len(evidence) + 1}",
            "feature": item["feature"],
            "feature_label": FEATURE_LABELS[
                item["feature"]
            ],
            "value": item["value"],
            "display_value": format_feature_value(
                item["feature"],
                item["value"],
            ),
            "shap_value": item["shap_value"],
            "direction": item["direction"],
            "sentence": format_evidence(item),
        })

    return evidence


def separate_evidence(evidence):
    """Separate score-increasing and decreasing factors."""

    positive = [
        item for item in evidence
        if item["shap_value"] > 0
    ]

    negative = [
        item for item in evidence
        if item["shap_value"] < 0
    ]

    positive.sort(
        key=lambda item: abs(
            item["shap_value"]
        ),
        reverse=True,
    )

    negative.sort(
        key=lambda item: abs(
            item["shap_value"]
        ),
        reverse=True,
    )

    return positive, negative


# =========================================================
# 6. DETERMINISTIC SUMMARY PLAN
# =========================================================

def deterministic_plan(
    evidence,
    max_positive=DEFAULT_MAX_POSITIVE,
    max_negative=DEFAULT_MAX_NEGATIVE,
):
    """
    Select the strongest positive and negative
    SHAP contributions without using an LLM.
    """

    positive, negative = separate_evidence(
        evidence
    )

    return {
        "positive": [
            item["evidence_id"]
            for item in positive[:max_positive]
        ],
        "negative": [
            item["evidence_id"]
            for item in negative[:max_negative]
        ],
        "style": "brief",
    }


# =========================================================
# 7. OPTIONAL LLM-ASSISTED SUMMARY PLAN
# =========================================================

def build_llm_prompt(
    explanation,
    evidence,
    max_positive,
    max_negative,
):
    """
    Construct a restricted prompt.

    The LLM only receives the information necessary
    to select relevant evidence.

    SIM IDs and run IDs are deliberately omitted.
    Ground-truth labels are not included.
    """

    payload = {
        "model_name": explanation["model_name"],
        "fraud_score": explanation["fraud_score"],
        "threshold": explanation["threshold"],
        "flagged": explanation["flagged"],
        "maximum_positive_factors": max_positive,
        "maximum_negative_factors": max_negative,
        "evidence": evidence,
    }

    instructions = """
You are assisting a telecom fraud analyst.

Select relevant evidence for a model explanation.

Rules:
1. Use only evidence IDs provided in the input.
2. Positive IDs must increase the model score.
3. Negative IDs must decrease the model score.
4. Include the strongest available contribution
   in each direction.
5. Respect the maximum number of factors.
6. Do not invent features, values or observations.
7. Do not claim that fraud has been confirmed.
8. Return JSON only, without additional prose.

Required JSON format:

{
    "positive": ["E1", "E2"],
    "negative": ["E3"],
    "style": "brief"
}

The style must be either "brief" or "structured".

Use empty lists when no evidence exists in a direction.

Input:
"""

    return instructions + json.dumps(
        payload,
        indent=2,
        allow_nan=False,
    )


def validate_llm_plan(
    response,
    evidence,
    max_positive,
    max_negative,
):
    """
    Validate an LLM's response before any of its
    selections are used in a case summary.

    Free-text claims are not accepted.
    """

    if isinstance(response, str):
        response = json.loads(response)

    if not isinstance(response, dict):
        raise ValueError(
            "LLM response must be a JSON object."
        )

    if set(response) != {
        "positive",
        "negative",
        "style",
    }:
        raise ValueError(
            "Unexpected LLM response fields."
        )

    if response["style"] not in {
        "brief",
        "structured",
    }:
        raise ValueError(
            "Unsupported summary style."
        )

    positive, negative = separate_evidence(
        evidence
    )

    directions = [
        ("positive", positive, max_positive),
        ("negative", negative, max_negative),
    ]

    for name, available, maximum in directions:

        chosen = response[name]

        if not isinstance(chosen, list):
            raise ValueError(
                f"{name} evidence must be a list."
            )

        if not all(
            isinstance(item, str)
            for item in chosen
        ):
            raise ValueError(
                "Evidence IDs must be strings."
            )

        if len(chosen) > maximum:
            raise ValueError(
                "Too many evidence items selected."
            )

        if len(chosen) != len(set(chosen)):
            raise ValueError(
                "Duplicate evidence IDs."
            )

        valid_ids = {
            item["evidence_id"]
            for item in available
        }

        if not set(chosen).issubset(valid_ids):
            raise ValueError(
                "Unknown or incorrectly classified "
                "evidence ID."
            )

        if available:

            strongest = available[0][
                "evidence_id"
            ]

            if strongest not in chosen:
                raise ValueError(
                    "Strongest contribution was omitted."
                )

    return deepcopy(response)


# =========================================================
# 8. RENDER THE VERIFIED CASE SUMMARY
# =========================================================

def render_summary(
    explanation,
    evidence,
    plan,
):
    """
    Render a readable summary exclusively from
    verified numerical evidence.
    """

    score = explanation["fraud_score"]

    threshold = explanation["threshold"]

    if explanation["flagged"]:

        opening = (
            f"SIM {explanation['sim_id']} was flagged "
            f"by the {explanation['model_name']} model "
            f"with a fraud score of {score:.2%}, "
            f"at or above the {threshold:.2%} threshold."
        )

    else:

        opening = (
            f"SIM {explanation['sim_id']} was not flagged "
            f"by the {explanation['model_name']} model. "
            f"Its fraud score of {score:.2%} was below "
            f"the {threshold:.2%} threshold."
        )

    if "window_hours" in explanation:

        hours = explanation["window_hours"]

        if hours == 24:
            opening += (
                " This is an end-of-day assessment "
                "using the available observation data."
            )

        else:
            opening += (
                f" This prediction uses the "
                f"{hours}h feature window."
            )

    by_id = {
        item["evidence_id"]: item
        for item in evidence
    }

    positive = [
        by_id[item]
        for item in plan["positive"]
    ]

    negative = [
        by_id[item]
        for item in plan["negative"]
    ]

    sections = [opening]

    if positive:

        sections.append(
            "Factors increasing the model score: "
            + " ".join(
                item["sentence"]
                for item in positive
            )
        )

    if negative:

        sections.append(
            "Factors decreasing the model score: "
            + " ".join(
                item["sentence"]
                for item in negative
            )
        )

    if not positive and not negative:

        sections.append(
            "No nonzero feature contributions "
            "were identified for this prediction."
        )

    if explanation["flagged"]:

        sections.append(
            "Recommended next step: an analyst "
            "should review the available evidence."
        )

    else:

        sections.append(
            "A score below the threshold does not "
            "rule out fraudulent activity."
        )

    sections.append(DISCLAIMER)

    separator = (
        "\n\n"
        if plan["style"] == "structured"
        else " "
    )

    return (
        separator.join(sections),
        positive + negative,
    )


# =========================================================
# 9. GENERATE A CASE SUMMARY
# =========================================================

def generate_case_summary(
    explanation,
    llm=None,
    max_positive=DEFAULT_MAX_POSITIVE,
    max_negative=DEFAULT_MAX_NEGATIVE,
):
    """
    Generate a case summary from a structured
    SHAP explanation.

    PARAMETERS
    ----------
    explanation:
        Dictionary produced by build_sim_explanation()
        or build_tree_sim_explanation().

    llm:
        Optional callable accepting a prompt string
        and returning a JSON string or dictionary.

        If omitted, deterministic generation is used.

        Invalid LLM responses or provider failures
        trigger a deterministic fallback.

    RETURNS
    -------
    A JSON-compatible draft case summary with
    evidence and pending analyst review status.
    """

    for name, value in (
        ("max_positive", max_positive),
        ("max_negative", max_negative),
    ):

        if (
            type(value) is not int
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    if llm is not None and not callable(llm):
        raise TypeError(
            "llm must be a callable."
        )

    validated = validate_explanation(
        explanation
    )

    evidence = build_evidence(
        validated
    )

    plan = deterministic_plan(
        evidence,
        max_positive,
        max_negative,
    )

    generation_method = "deterministic"

    generation_warning = None

    if llm is not None:

        prompt = build_llm_prompt(
            validated,
            evidence,
            max_positive,
            max_negative,
        )

        try:

            response = llm(prompt)

            plan = validate_llm_plan(
                response,
                evidence,
                max_positive,
                max_negative,
            )

            generation_method = "llm_assisted"

        except Exception:

            # Do not expose provider errors or
            # potentially sensitive response contents.
            #
            # Use only our verified deterministic
            # summary when LLM validation fails.

            generation_method = (
                "deterministic_fallback"
            )

            generation_warning = (
                "LLM generation or validation failed. "
                "A verified template summary was used."
            )

    summary_text, selected = render_summary(
        validated,
        evidence,
        plan,
    )

    result = {
        "summary_id": str(uuid4()),
        "sim_id": validated["sim_id"],
        "model_name": validated["model_name"],
        "fraud_score": validated["fraud_score"],
        "threshold": validated["threshold"],
        "flagged": validated["flagged"],
        "generation_method": generation_method,
        "generation_warning": generation_warning,
        "summary_text": summary_text,
        "selected_evidence": selected,
        "available_evidence_count": len(evidence),
        "created_at": utc_now(),

        # Human review is separate from the model's
        # classification and alert status.

        "review_status": "pending_review",
        "reviewed_by": None,
        "reviewed_at": None,
        "review_notes": None,
    }

    for key in ("run_id", "window_hours"):

        if key in validated:
            result[key] = validated[key]

    return result


# =========================================================
# 10. ANALYST REVIEW
# =========================================================

def review_summary(
    summary,
    decision,
    reviewer,
    notes=None,
):
    """
    Approve or reject a pending case summary.

    IMPORTANT:
    This reviews the summary text, not whether the
    underlying SIM actually committed fraud.

    Returns a new dictionary. The original draft
    is not modified.

    Persistent storage and reviewer authentication
    must be handled by the API/dashboard.
    """

    if not isinstance(summary, dict):
        raise TypeError(
            "Summary must be a dictionary."
        )

    if summary.get("review_status") != (
        "pending_review"
    ):
        raise ValueError(
            "Only pending summaries can be reviewed."
        )

    required_text(
        summary.get("summary_text"),
        "summary_text",
    )

    if decision not in {
        "approved",
        "rejected",
    }:
        raise ValueError(
            "Decision must be approved or rejected."
        )

    reviewer = required_text(
        reviewer,
        "reviewer",
    )

    if notes is not None:

        notes = required_text(
            notes,
            "review notes",
        )

    if decision == "rejected" and not notes:
        raise ValueError(
            "Rejected summaries require review notes."
        )

    reviewed = deepcopy(summary)

    reviewed["review_status"] = decision

    reviewed["reviewed_by"] = reviewer

    reviewed["reviewed_at"] = utc_now()

    reviewed["review_notes"] = notes

    return reviewed


def get_approved_summary(summary):
    """
    Return summary text for reporting only after
    the draft has been approved.
    """

    if summary.get("review_status") != "approved":

        raise ValueError(
            "Summary must be approved before reporting."
        )

    return required_text(
        summary.get("summary_text"),
        "summary_text",
    )


# =========================================================
# 11. JSON FILE HELPERS
# =========================================================

def load_explanation(path):
    """Load a structured SHAP explanation JSON file."""

    path = Path(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def save_summary(summary, path):
    """Save a JSON-compatible summary."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
            ensure_ascii=False,
        )

    return path


# =========================================================
# 12. COMMAND-LINE DEMONSTRATION
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate a draft Voyager fraud case "
            "summary from a structured SHAP explanation."
        )
    )

    parser.add_argument(
        "--explanation",
        type=Path,
        default=DEFAULT_EXPLANATION_PATH,
        help="Path to the SHAP explanation JSON file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for the draft summary JSON.",
    )

    args = parser.parse_args()

    explanation = load_explanation(
        args.explanation
    )

    summary = generate_case_summary(
        explanation
    )

    print("Voyager - Case Summary")
    print("======================")

    print("\nSIM:", summary["sim_id"])

    print("Model:", summary["model_name"])

    print(
        "Fraud score:",
        f"{summary['fraud_score']:.2%}",
    )

    print(
        "Generation method:",
        summary["generation_method"],
    )

    print(
        "Review status:",
        summary["review_status"],
    )

    print("\n========== DRAFT SUMMARY ==========\n")

    print(summary["summary_text"])

    print("\n========== SELECTED EVIDENCE ==========\n")

    for item in summary["selected_evidence"]:

        print(
            f"{item['feature']}: "
            f"{item['display_value']} "
            f"(SHAP {item['shap_value']:+.6f})"
        )

    if args.output is not None:

        if (
            args.output.resolve()
            == args.explanation.resolve()
        ):
            raise ValueError(
                "Summary output must not overwrite "
                "the original SHAP explanation."
            )

        path = save_summary(
            summary,
            args.output,
        )

        print(f"\nSaved draft summary to: {path}")

    print(
        "\nAnalyst approval is required "
        "before reporting."
    )


if __name__ == "__main__":
    main()
