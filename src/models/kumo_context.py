"""Utilities for preparing class-balanced Kumo-Tabular context data."""

from __future__ import annotations

import pandas as pd


def build_class_balanced_context(
    train_df: pd.DataFrame,
    *,
    context_size: int,
    positive_share: float,
    window_hours: int,
    target_col: str = "is_fraud",
    split_col: str = "split",
    run_col: str = "run_id",
    sim_col: str = "sim_id",
    window_col: str = "window_hours",
    random_state: int = 44,
) -> pd.DataFrame:
    """
    Select a reproducible class-balanced context from training data.

    Positive class:
        is_fraud = 1 (SIM-Box)

    Negative class:
        is_fraud = 0 (Normal SIM)

    Only training rows are accepted. A single observation
    window is selected to avoid sampling multiple windows
    of the same SIM in one context.
    """

    if train_df.empty:
        raise ValueError("Training DataFrame is empty.")

    if not isinstance(context_size, int) or context_size < 2:
        raise ValueError("context_size must be an integer >= 2.")

    if not 0 < positive_share < 1:
        raise ValueError("positive_share must be between 0 and 1.")

    required_cols = [
        target_col,
        split_col,
        run_col,
        sim_col,
        window_col,
    ]

    missing = [
        col for col in required_cols
        if col not in train_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Never accept validation or test rows as context.
    split_values = (
        train_df[split_col]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    if split_values.isna().any() or not split_values.eq("train").all():
        raise ValueError(
            "Context data must contain training rows only."
        )

    work = train_df.copy()

    # Use one observation window per experiment.
    window_values = pd.to_numeric(
        work[window_col],
        errors="coerce"
    )

    work = work.loc[
        window_values == window_hours
    ].copy()

    if work.empty:
        raise ValueError(
            f"No training rows found for window={window_hours}h."
        )

    # Validate labels.
    labels = pd.to_numeric(
        work[target_col],
        errors="coerce"
    )

    if labels.isna().any():
        raise ValueError("Missing or invalid fraud labels.")

    if not labels.isin([0, 1]).all():
        raise ValueError("Fraud labels must contain only 0 and 1.")

    work[target_col] = labels.astype(int)

    # Require valid identifiers for tracking.
    if work[[run_col, sim_col]].isna().any().any():
        raise ValueError("Missing run_id or sim_id.")

    # One row per SIM in each simulation and window.
    if work.duplicated([run_col, sim_col]).any():
        raise ValueError(
            "Duplicate SIM observations found in the selected window."
        )

    # Calculate the requested class counts.
    n_positive = round(context_size * positive_share)
    n_negative = context_size - n_positive

    if n_positive < 1 or n_negative < 1:
        raise ValueError(
            "Context size is too small for the requested class ratio."
        )

    fraud_rows = work.loc[work[target_col] == 1]
    normal_rows = work.loc[work[target_col] == 0]

    if len(fraud_rows) < n_positive:
        raise ValueError(
            f"Not enough SIM-Box rows: "
            f"required {n_positive}, available {len(fraud_rows)}."
        )

    if len(normal_rows) < n_negative:
        raise ValueError(
            f"Not enough Normal rows: "
            f"required {n_negative}, available {len(normal_rows)}."
        )

    # Sample each class independently.
    fraud_sample = fraud_rows.sample(
        n=n_positive,
        random_state=random_state,
        replace=False,
    )

    normal_sample = normal_rows.sample(
        n=n_negative,
        random_state=random_state,
        replace=False,
    )

    # Combine and shuffle.
    context = pd.concat(
        [fraud_sample, normal_sample],
        ignore_index=True,
    )

    context = context.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    return context