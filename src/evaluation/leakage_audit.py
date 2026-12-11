
"""
Voyager - SIM-Box Fraud Detection
H2 Dataset-Level Leakage Audit

Role 5: Evaluation & XAI Specialist

PURPOSE
-------
Reproduce the dataset-level leakage audit on the
processed FraudZen datasets.

This script performs read-only integrity checks.

It does not:
    - Train models.
    - Score the held-out test dataset.
    - Modify raw or processed datasets.
    - Modify model checkpoints.

USAGE
-----
python -m src.evaluation.leakage_audit \
    --fraudzen-root "PATH_TO_FRAUDZEN_CDRS"
"""

import argparse

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.extract import (
    extract_fraudzen_scenario,
    load_fraud_users,
)

from src.data.split import (
    _build_equivalence_groups,
    infer_scenario_family,
)

from src.features.build_dataset import (
    find_runs,
    split_runs,
)

from src.features.sim_graph_features import (
    LOCAL_PREFIX,
)

from src.models.pipeline import (
    select_feature_columns,
)


# =========================================================
# 1. AUDIT CONFIGURATION
# =========================================================

SPLITS = ("train", "validation", "test")

WINDOWS = (1, 6, 24)

KEY_COLUMNS = [
    "run_id",
    "sim_id",
    "window_hours",
]

SIM_COLUMNS = [
    "run_id",
    "sim_id",
]

METADATA_COLUMNS = [
    "first_activity",
    "run_end",
    "observed_hours",
    "is_window_complete",
]

REQUIRED_COLUMNS = (
    KEY_COLUMNS
    + METADATA_COLUMNS
    + ["is_fraud", "split"]
)

# Independent reference list from the H2 audit.
# Do not automatically import the model's allowlist,
# because we want to verify it against our own
# audited feature specification.

APPROVED_FEATURES = {
    "call_count",
    "out_calls",
    "in_calls",
    "out_in_ratio",
    "total_duration_sec",
    "mean_duration_sec",
    "night_calls",
    "night_call_share",
    "mean_inter_call_sec",
    "unique_cells",
    "cell_switches",
    "out_contacts",
    "in_contacts",
    "contacts",
    "callback_share",
    "data_volume",
}


# =========================================================
# 2. AUDIT RESULT TRACKER
# =========================================================

class AuditResults:
    """Track passed and failed integrity checks."""

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0

    def check(self, description, condition, details=""):

        if bool(condition):
            self.passed += 1
            status = "PASS"
        else:
            self.failed += 1
            status = "FAIL"

        print(f"[{status}] {description}")

        if details:
            print(f"       {details}")

    def warn(self, message):

        self.warnings += 1

        print(f"[WARNING] {message}")

    def summary(self):

        print("\n========== AUDIT RESULT ==========")

        print("Passed checks:", self.passed)
        print("Failed checks:", self.failed)
        print("Warnings:", self.warnings)

        if self.failed == 0:
            print(
                "RESULT: All implemented integrity "
                "checks passed."
            )
        else:
            print(
                "RESULT: One or more integrity "
                "checks failed."
            )


# =========================================================
# 3. LOAD PROCESSED DATASETS
# =========================================================

def load_datasets(processed_dir):

    processed_dir = Path(processed_dir)

    datasets = {}

    for split in SPLITS:

        path = (
            processed_dir
            / f"{split}_features.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found: {path}"
            )

        df = pd.read_parquet(path)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{split} dataset missing columns: "
                f"{missing}"
            )

        if df.empty:
            raise ValueError(
                f"{split} dataset is empty."
            )

        datasets[split] = df

    return datasets


# =========================================================
# 4. STRUCTURAL DATASET AUDIT
# =========================================================

def audit_structure(datasets, results):

    print("\n========== DATASET STRUCTURE ==========")

    for split, df in datasets.items():

        print(f"\n--- {split.upper()} ---")

        sim_count = (
            df[SIM_COLUMNS]
            .drop_duplicates()
            .shape[0]
        )

        fraud_count = (
            df.loc[
                df["is_fraud"] == 1,
                SIM_COLUMNS,
            ]
            .drop_duplicates()
            .shape[0]
        )

        print("Rows:", len(df))
        print("Runs:", df["run_id"].nunique())
        print("SIM-run combinations:", sim_count)
        print("Fraud SIM-run combinations:", fraud_count)

        print(
            "Fraud prevalence:",
            f"{100 * fraud_count / sim_count:.4f}%"
        )

        missing_keys = int(
            df[KEY_COLUMNS]
            .isna()
            .sum()
            .sum()
        )

        results.check(
            "No missing SIM-window identifiers",
            missing_keys == 0,
            f"Missing values: {missing_keys}",
        )

        duplicates = int(
            df.duplicated(KEY_COLUMNS).sum()
        )

        results.check(
            "No duplicate SIM-window rows",
            duplicates == 0,
            f"Duplicates: {duplicates}",
        )

        wrong_split = int(
            (~df["split"].eq(split).fillna(False))
            .sum()
        )

        results.check(
            "Correct dataset split assignments",
            wrong_split == 0,
            f"Incorrect assignments: {wrong_split}",
        )

        invalid_labels = int(
            (~df["is_fraud"].isin([0, 1])).sum()
        )

        results.check(
            "All fraud labels are binary",
            invalid_labels == 0,
            f"Invalid labels: {invalid_labels}",
        )

        inconsistent_labels = int(
            (
                df.groupby(SIM_COLUMNS)
                ["is_fraud"]
                .nunique() > 1
            ).sum()
        )

        results.check(
            "Consistent fraud labels across windows",
            inconsistent_labels == 0,
            f"Inconsistent SIMs: {inconsistent_labels}",
        )

        invalid_windows = int(
            (~df["window_hours"].isin(WINDOWS)).sum()
        )

        window_counts = (
            df.groupby(SIM_COLUMNS)
            ["window_hours"]
            .nunique()
        )

        incomplete_sets = int(
            (window_counts != len(WINDOWS)).sum()
        )

        results.check(
            "All SIMs have the expected feature rows",
            invalid_windows == 0
            and incomplete_sets == 0,
            f"Invalid windows: {invalid_windows}; "
            f"incomplete row sets: {incomplete_sets}",
        )


# =========================================================
# 5. SPLIT ISOLATION AUDIT
# =========================================================

def audit_split_isolation(datasets, results):

    print("\n========== SPLIT ISOLATION ==========")

    run_sets = {
        split: set(df["run_id"].dropna())
        for split, df in datasets.items()
    }

    for a, b in combinations(SPLITS, 2):

        overlap = run_sets[a] & run_sets[b]

        results.check(
            f"{a} vs {b}: no run overlap",
            len(overlap) == 0,
            f"Overlapping runs: {len(overlap)}",
        )

        if overlap:
            print(sorted(overlap))

    all_runs = sorted(
        set().union(*run_sets.values())
    )

    # Use the same variant grouping definition
    # as the official simulation splitting module.

    groups = _build_equivalence_groups(all_runs)

    group_splits = {}

    for split, run_ids in run_sets.items():

        for run_id in run_ids:

            group = groups[run_id]

            group_splits.setdefault(
                group, set()
            ).add(split)

    leaking_groups = {
        group: assigned
        for group, assigned in group_splits.items()
        if len(assigned) > 1
    }

    results.check(
        "Related simulation variants stay together",
        len(leaking_groups) == 0,
        f"Overlapping variant groups: "
        f"{len(leaking_groups)}",
    )

    if leaking_groups:
        print(leaking_groups)

    # Report the scenario distribution for transparency.

    family_rows = []

    for split, run_ids in run_sets.items():

        for run_id in run_ids:

            family_rows.append({
                "split": split,
                "run_id": run_id,
                "family": infer_scenario_family(run_id),
            })

    family_df = pd.DataFrame(family_rows)

    print("\nSimulation families by split:")

    print(
        pd.crosstab(
            family_df["family"],
            family_df["split"],
        )
        .reindex(columns=SPLITS, fill_value=0)
        .to_string()
    )


# =========================================================
# 6. MODEL INPUT AUDIT
# =========================================================

def audit_features(datasets, results):

    print("\n========== MODEL INPUT FEATURES ==========")

    selected = {}

    for split, df in datasets.items():

        columns = select_feature_columns(df)

        selected[split] = columns

        actual = set(columns)

        unexpected = actual - APPROVED_FEATURES
        missing = APPROVED_FEATURES - actual

        results.check(
            f"{split}: exactly {len(APPROVED_FEATURES)} approved features",
            actual == APPROVED_FEATURES,
            f"Selected: {len(columns)}; "
            f"unexpected: {sorted(unexpected)}; "
            f"missing: {sorted(missing)}",
        )

    results.check(
        "Consistent feature order across splits",
        all(
            selected[split] == selected["train"]
            for split in SPLITS
        ),
    )

    print("\nSelected training features:")

    for feature in selected["train"]:
        print("-", feature)

    # Verify that newly introduced numeric metadata
    # is not automatically accepted as model input.

    probe = datasets["train"].head(5).copy()

    probe["y_true"] = probe["is_fraud"]

    probe["fraud_label"] = probe["is_fraud"]

    probe["fraud_strategy_code"] = 1

    probe["y_score"] = 0.99

    probe["unexpected_numeric_column"] = 123

    probe_features = set(
        select_feature_columns(probe)
    )

    results.check(
        "Feature allowlist rejects new numeric metadata",
        probe_features == APPROVED_FEATURES,
        f"Unexpected selected inputs: "
        f"{sorted(probe_features - APPROVED_FEATURES)}",
    )


# =========================================================
# 7. OBSERVATION METADATA AUDIT
# =========================================================

def audit_observations(datasets, results):

    print("\n========== OBSERVATION WINDOWS ==========")

    combined = []

    for split, df in datasets.items():

        print(f"\n--- {split.upper()} ---")

        missing_metadata = int(
            df[METADATA_COLUMNS]
            .isna()
            .sum()
            .sum()
        )

        results.check(
            "No missing observation metadata",
            missing_metadata == 0,
            f"Missing values: {missing_metadata}",
        )

        first = pd.to_datetime(
            df["first_activity"],
            errors="coerce",
            utc=True,
        )

        end = pd.to_datetime(
            df["run_end"],
            errors="coerce",
            utc=True,
        )

        valid_times = (
            first.notna()
            & end.notna()
            & (end >= first)
        )

        results.check(
            "Valid observation timestamps",
            valid_times.all(),
            f"Invalid timestamp rows: "
            f"{int((~valid_times).sum())}",
        )

        consistency = (
            df.groupby(SIM_COLUMNS)[
                ["first_activity", "run_end"]
            ]
            .nunique()
        )

        results.check(
            "Consistent observation times across windows",
            not (consistency > 1).any().any(),
        )

        run_end_counts = (
            df.groupby("run_id")
            ["run_end"]
            .nunique()
        )

        results.check(
            "Consistent simulation end time",
            not (run_end_counts > 1).any(),
        )

        available = end - first

        requested = pd.to_timedelta(
            df["window_hours"],
            unit="h",
        )

        expected_complete = available >= requested

        valid_flags = df["is_window_complete"].isin(
            [True, False]
        )

        matching_flags = (
            df["is_window_complete"]
            .eq(expected_complete)
            .fillna(False)
        )

        results.check(
            "Window completeness matches timestamps",
            valid_flags.all() and matching_flags.all(),
            f"Inconsistent flags: "
            f"{int((~matching_flags).sum())}",
        )

        expected_hours = np.minimum(
            available.dt.total_seconds()
            .to_numpy() / 3600.0,

            df["window_hours"].to_numpy(),
        )

        observed_hours = pd.to_numeric(
            df["observed_hours"],
            errors="coerce",
        )

        matching_hours = np.isclose(
            observed_hours.to_numpy(dtype=float),
            expected_hours,
            rtol=0,
            atol=1e-6,
        )

        results.check(
            "Observed hours match timestamps",
            matching_hours.all(),
            f"Inconsistent rows: "
            f"{int((~matching_hours).sum())}",
        )

        # Observation coverage is a methodology
        # finding, not automatically a leakage failure.

        coverage = pd.DataFrame({
            "window_hours": df["window_hours"],
            "is_fraud": df["is_fraud"],
            "complete": expected_complete,
        })

        combined.append(coverage)

        print("\nAll SIMs:")
        print(window_summary(coverage).to_string())

        print("\nFraud SIMs only:")
        print(
            window_summary(
                coverage[coverage["is_fraud"] == 1]
            ).to_string()
        )

    all_coverage = pd.concat(
        combined,
        ignore_index=True,
    )

    print("\n========== OVERALL WINDOW COVERAGE ==========")

    overall = window_summary(all_coverage)

    print(overall.to_string())

    print("\nOverall fraud window coverage:")

    print(
        window_summary(
            all_coverage[
                all_coverage["is_fraud"] == 1
            ]
        ).to_string()
    )

    if (
        24 in overall.index
        and overall.loc[24, "complete_percent"] < 100
    ):
        results.warn(
            "Nominal 24h windows include incomplete "
            "observations. Treat them as an end-of-day "
            "assessment rather than strict 24h detection."
        )


def window_summary(df):

    summary = df.groupby("window_hours").agg(
        total_rows=("complete", "size"),
        complete_windows=("complete", "sum"),
    )

    summary["incomplete_windows"] = (
        summary["total_rows"]
        - summary["complete_windows"]
    )

    summary["complete_percent"] = (
        100
        * summary["complete_windows"]
        / summary["total_rows"]
    ).round(6)

    return summary


# =========================================================
# 8. GROUND-TRUTH LABEL AUDIT
# =========================================================

def audit_ground_truth(
    datasets,
    fraudzen_root,
    config_path,
    results,
):

    print("\n========== GROUND-TRUTH AUDIT ==========")

    all_data = pd.concat(
        datasets.values(),
        ignore_index=True,
    )

    runs = find_runs(fraudzen_root)

    expected_splits = split_runs(
        list(runs),
        config_path=config_path,
    )

    raw_runs = set(runs)
    processed_runs = set(all_data["run_id"])

    missing_runs = raw_runs - processed_runs
    unexpected_runs = processed_runs - raw_runs

    results.check(
        "All raw simulations are represented",
        len(missing_runs) == 0,
        f"Missing runs: {sorted(missing_runs)}",
    )

    results.check(
        "No unexpected simulations",
        len(unexpected_runs) == 0,
        f"Unexpected runs: {sorted(unexpected_runs)}",
    )

    total_raw_fraud = 0
    total_processed_fraud = 0
    total_mismatches = 0

    missing_label_files = 0
    split_mismatches = 0

    missing_by_run = {}

    for run_id, run_dir in runs.items():

        run_data = all_data[
            all_data["run_id"] == run_id
        ]

        if set(run_data["split"]) != {
            expected_splits[run_id]
        }:
            split_mismatches += 1

        label_path = (
            run_dir / "fraudulentUsers.txt"
        )

        if not label_path.exists():

            missing_label_files += 1

            print("Missing label file:", run_id)

            continue

        fraud_users = load_fraud_users(label_path)

        expected_labels = (
            run_data["sim_id"]
            .astype(str)
            .isin(fraud_users)
            .astype(int)
        )

        mismatches = int(
            (
                ~run_data["is_fraud"]
                .eq(expected_labels)
                .fillna(False)
            ).sum()
        )

        total_mismatches += mismatches

        represented_sims = set(
            run_data["sim_id"].astype(str)
        )

        represented_fraud = (
            fraud_users & represented_sims
        )

        missing_fraud = (
            fraud_users - represented_sims
        )

        total_raw_fraud += len(fraud_users)

        total_processed_fraud += len(
            represented_fraud
        )

        if missing_fraud:

            missing_by_run[run_id] = {
                "run_dir": run_dir,
                "split": expected_splits[run_id],
                "sim_ids": missing_fraud,
            }

            print(
                f"{run_id}: "
                f"{len(missing_fraud)} absent fraud SIMs"
            )

    results.check(
        "All ground-truth label files exist",
        missing_label_files == 0,
        f"Missing files: {missing_label_files}",
    )

    results.check(
        "Official split assignments match",
        split_mismatches == 0,
        f"Mismatched runs: {split_mismatches}",
    )

    results.check(
        "Processed labels match ground truth",
        total_mismatches == 0,
        f"Incorrect label rows: {total_mismatches}",
    )

    total_missing = sum(
        len(details["sim_ids"])
        for details in missing_by_run.values()
    )

    print("\nRaw fraudulent SIM-run pairs:", total_raw_fraud)

    print(
        "Represented fraudulent SIM-run pairs:",
        total_processed_fraud,
    )

    print("Absent fraudulent SIM-run pairs:", total_missing)

    if total_raw_fraud:

        coverage = (
            100
            * total_processed_fraud
            / total_raw_fraud
        )

        print(f"Fraud SIM coverage: {coverage:.4f}%")

    if missing_label_files:
        results.warn(
            "Coverage is based only on runs with "
            "available label files."
        )

    return missing_by_run


# =========================================================
# 9. INVESTIGATE MISSING FRAUD SIMS
# =========================================================

def clean_ids(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lstrip("+")
    )


def investigate_missing_fraud(
    missing_by_run,
    config_path,
    results,
):

    print("\n========== MISSING FRAUD INVESTIGATION ==========")

    reason_counts = Counter()
    split_counts = Counter()

    for run_id, details in missing_by_run.items():

        records = extract_fraudzen_scenario(
            details["run_dir"],
            config_path=config_path,
            run_id=run_id,
        )

        callers = clean_ids(
            records["caller_id"]
        )

        callees = clean_ids(
            records["callee_id"]
        )

        timestamps = pd.to_datetime(
            records["timestamp"],
            errors="coerce",
            utc=True,
        )

        run_start = timestamps.min()

        cutoff = (
            run_start + pd.Timedelta(hours=24)
        )

        run_reasons = Counter()

        for sim_id in sorted(details["sim_ids"]):

            appeared = (
                (callers == sim_id)
                | (callees == sim_id)
            )

            activity = timestamps[appeared]

            valid = activity.dropna()

            if activity.empty:

                reason = "No activity in extracted trace"

            elif valid.empty:

                reason = "No valid activity timestamps"

            elif not sim_id.startswith(LOCAL_PREFIX):

                reason = "Excluded by local operator prefix"

            elif not (valid < cutoff).any():

                reason = "Activity outside 24h cap"

            else:

                reason = (
                    "UNEXPECTED: valid activity within cap"
                )

            reason_counts[reason] += 1

            split_counts[
                (details["split"], reason)
            ] += 1

            run_reasons[reason] += 1

        print(f"\n{run_id}")

        for reason, count in run_reasons.items():
            print(f"  {reason}: {count}")

    print("\nMissing fraud summary:")

    print(
        "Total absent fraud SIMs:",
        sum(reason_counts.values()),
    )

    for reason, count in reason_counts.items():
        print(f"{reason}: {count}")

    print("\nReasons by split:")

    for (split, reason), count in sorted(
        split_counts.items()
    ):
        print(f"{split} | {reason}: {count}")

    unexpected = reason_counts[
        "UNEXPECTED: valid activity within cap"
    ]

    results.check(
        "No unexpected feature extraction exclusions",
        unexpected == 0,
        f"Potential extraction problems: {unexpected}",
    )

    if reason_counts:

        results.warn(
            "Some ground-truth fraud SIMs are absent "
            "from the feature dataset. Account for these "
            "when reporting overall detection coverage."
        )


# =========================================================
# 10. RUN COMPLETE DATASET AUDIT
# =========================================================



# =========================================================
# ADDITIONAL SUBSCRIBER AND FEATURE INTEGRITY CHECKS
# =========================================================

def audit_subscribers(datasets, results):
    """Independently verify subscriber membership."""

    print("\n========== SUBSCRIBER ISOLATION ==========")

    initial_failures = results.failed

    required = {
        "run_id",
        "sim_id",
        "window_hours",
        "split",
        "is_fraud",
        "seen_in_train",
    }

    numbers = {}

    for split in SPLITS:

        frame = datasets[split]

        missing = required - set(frame.columns)

        results.check(
            f"{split}: subscriber metadata exists",
            not missing,
            f"Missing columns: {sorted(missing)}",
        )

        if missing:
            return False

        normalized = frame["sim_id"].astype(str).str.strip()

        valid = (
            frame["sim_id"].notna().all()
            and normalized.ne("").all()
            and frame["seen_in_train"].notna().all()
            and pd.api.types.is_bool_dtype(
                frame["seen_in_train"]
            )
            and frame["split"].eq(split).all()
            and frame["is_fraud"].isin([0, 1]).all()
        )

        results.check(
            f"{split}: valid subscriber metadata",
            valid,
        )

        if not valid:
            return False

        numbers[split] = normalized

        features = select_feature_columns(frame)

        results.check(
            f"{split}: seen_in_train excluded from model inputs",
            "seen_in_train" not in features,
        )

    train_numbers = set(numbers["train"])

    results.check(
        "All training subscribers marked as seen",
        datasets["train"]["seen_in_train"].all(),
    )

    for split in ("validation", "test"):

        frame = datasets[split]

        actual_seen = numbers[split].isin(train_numbers)

        mismatch = int(
            actual_seen.ne(frame["seen_in_train"]).sum()
        )

        results.check(
            f"{split}: correct seen_in_train flags",
            mismatch == 0,
            f"Incorrect flags: {mismatch}",
        )

        new_numbers = set(
            numbers[split][~frame["seen_in_train"]]
        )

        overlap = new_numbers & train_numbers

        results.check(
            f"{split}: new subscribers absent from train",
            not overlap,
            f"Overlapping phone numbers: {len(overlap)}",
        )

        print(f"\n--- {split.upper()} ---")

        print(
            "Unique phone numbers:",
            numbers[split].nunique(),
        )

        print(
            "Previously seen phone numbers:",
            numbers[split][actual_seen].nunique(),
        )

        print(
            "New phone numbers:",
            len(new_numbers),
        )

        seen_fraud = int(
            (
                frame["window_hours"].eq(24)
                & frame["is_fraud"].eq(1)
                & actual_seen
            ).sum()
        )

        print(
            "Previously seen fraudulent observations:",
            seen_fraud,
        )

        if seen_fraud:

            results.warn(
                f"{split}: {seen_fraud} fraudulent "
                "end-of-day observations have phone "
                "numbers present in training."
            )

    shared = (
        set(numbers["validation"])
        & set(numbers["test"])
    )

    shared_new = shared - train_numbers

    print(
        "\nValidation/test shared phone numbers:",
        len(shared),
    )

    print(
        "Shared validation/test numbers unseen in train:",
        len(shared_new),
    )

    if shared:

        results.warn(
            "Validation and test share subscriber "
            "identities. They are isolated by run, "
            "but not completely by phone number."
        )

    return results.failed == initial_failures


def audit_data_volume(datasets, results):
    """Check numerical and temporal integrity of data_volume."""

    print("\n========== INTERNET DATA VOLUME ==========")

    for split, frame in datasets.items():

        exists = "data_volume" in frame.columns

        results.check(
            f"{split}: data_volume exists",
            exists,
        )

        if not exists:
            continue

        numeric = (
            pd.api.types.is_numeric_dtype(
                frame["data_volume"]
            )
            and not pd.api.types.is_bool_dtype(
                frame["data_volume"]
            )
        )

        values = pd.to_numeric(
            frame["data_volume"],
            errors="coerce",
        ).to_numpy(dtype=float)

        valid = (
            np.isfinite(values)
            & (values >= 0)
        )

        results.check(
            f"{split}: numeric, finite, nonnegative data volume",
            numeric and valid.all(),
            f"Invalid values: {int((~valid).sum())}",
        )

        if not numeric or not valid.all():
            continue

        duplicates = frame.duplicated(
            KEY_COLUMNS
        ).any()

        if duplicates:

            results.check(
                f"{split}: unique data-volume observations",
                False,
            )

            continue

        wide = frame.pivot(
            index=SIM_COLUMNS,
            columns="window_hours",
            values="data_volume",
        )

        complete = (
            set(wide.columns) == set(WINDOWS)
            and wide[list(WINDOWS)].notna().all().all()
        )

        results.check(
            f"{split}: complete data-volume row sets",
            complete,
        )

        if not complete:
            continue

        decreasing = (
            (wide[6] < wide[1] - 1e-8)
            | (wide[24] < wide[6] - 1e-8)
        )

        results.check(
            f"{split}: cumulative data volume does not decrease",
            not decreasing.any(),
            f"Violations: {int(decreasing.sum())}",
        )

        # Avoid inspecting test feature distributions
        # for model development decisions.

        if split != "test":

            print(
                f"{split}: nonzero data-volume rows:",
                int((values > 0).sum()),
            )

            if not (values > 0).any():

                results.warn(
                    f"{split}: data_volume is zero "
                    "for every observation."
                )


def count_exact_copies(train, evaluation, features):
    """Count matching normal EOD observations.

    A match requires the same phone number and identical
    values for every supplied behavioral feature.

    This is not a test for identical behavior between
    different phone numbers.
    """

    columns = ["sim_id"] + list(features)

    def normal_eod(frame):

        selected = frame.loc[
            frame["window_hours"].eq(24)
            & frame["is_fraud"].eq(0),
            columns,
        ].copy()

        selected["sim_id"] = (
            selected["sim_id"].astype(str).str.strip()
        )

        return selected

    reference = normal_eod(train).drop_duplicates()

    observations = normal_eod(evaluation)

    matched = observations.merge(
        reference,
        on=columns,
        how="left",
        indicator=True,
        validate="many_to_one",
    )

    copies = int(
        matched["_merge"].eq("both").sum()
    )

    return copies, len(observations)


def audit_exact_copies(datasets, results):
    """Audit repeated normal validation observations."""

    print("\n========== EXACT FEATURE COPIES ==========")

    train = datasets["train"]
    validation = datasets["validation"]

    features = select_feature_columns(train)

    if set(features) != APPROVED_FEATURES:
        return

    if not set(features).issubset(validation.columns):
        return

    flags = validation["seen_in_train"]

    populations = {
        "all_sims": validation,
        "new_sims": validation.loc[~flags],
    }

    for population, frame in populations.items():

        copies, total = count_exact_copies(
            train,
            frame,
            features,
        )

        rate = copies / total if total else np.nan

        print(
            f"{population}: {copies}/{total} "
            f"exact copies ({rate:.2%})"
        )

        if population == "new_sims":

            results.check(
                "No same-number exact copies among "
                "new normal validation observations",
                total > 0 and copies == 0,
            )

        elif copies:

            results.warn(
                "All-SIM validation includes repeated "
                "normal subscriber observations."
            )


def build_population_summary(datasets):
    """Summarize both evaluation cohorts.

    Strict 1h and 6h require complete observation windows.
    Nominal 24h retains all end-of-day observations.

    No models are trained or scored.
    """

    rows = []

    for split in ("validation", "test"):

        frame = datasets[split]

        for hours in WINDOWS:

            represented = frame.loc[
                frame["window_hours"].eq(hours)
            ]

            populations = {
                "all_sims": represented,
                "new_sims": represented.loc[
                    ~represented["seen_in_train"]
                ],
            }

            for population, part in populations.items():

                eligible = part

                if hours in (1, 6):

                    eligible = part.loc[
                        part["is_window_complete"].eq(True)
                    ]

                total = len(eligible)

                fraud = int(
                    eligible["is_fraud"].sum()
                )

                represented_fraud = int(
                    part["is_fraud"].sum()
                )

                rows.append({
                    "split": split,
                    "window_hours": hours,
                    "population": population,
                    "represented_sims": len(part),
                    "eligible_sims": total,
                    "eligible_fraud": fraud,
                    "eligible_normal": total - fraud,
                    "censored_sims": len(part) - total,
                    "censored_fraud": (
                        represented_fraud - fraud
                    ),
                    "fraud_prevalence": (
                        fraud / total if total else np.nan
                    ),
                })

    return pd.DataFrame(rows)


def audit_historical_exposure(
    current_test_runs,
    legacy_runs,
    results,
):
    """Report test runs previously assigned to development."""

    print("\n========== HISTORICAL TEST EXPOSURE ==========")

    current_test_runs = set(current_test_runs)

    for split in SPLITS:

        overlap = sorted(
            current_test_runs & set(legacy_runs[split])
        )

        print(f"Previously {split}: {len(overlap)}")

        for run in overlap:
            print(f"  - {run}")

    exposed = current_test_runs & (
        set(legacy_runs["train"])
        | set(legacy_runs["validation"])
    )

    if exposed:

        results.warn(
            f"{len(exposed)} current test runs were "
            "previously allocated to development. "
            "Disclose this when reporting final results."
        )

    else:

        results.check(
            "No historical test-run exposure",
            True,
        )

    return exposed


def audit_legacy_dataset(
    datasets,
    legacy_dir,
    results,
):
    """Compare legacy and current run assignments."""

    if legacy_dir is None:

        results.warn(
            "Historical test exposure was not checked "
            "because no legacy dataset was supplied."
        )

        return

    legacy_dir = Path(legacy_dir)

    legacy_runs = {
        split: set(
            pd.read_parquet(
                legacy_dir / f"{split}_features.parquet",
                columns=["run_id"],
            )["run_id"]
        )
        for split in SPLITS
    }

    audit_historical_exposure(
        datasets["test"]["run_id"],
        legacy_runs,
        results,
    )


def run_audit(
    fraudzen_root,
    processed_dir="data/processed",
    config_path="configs/config.yaml",
    legacy_dir=None,
):

    results = AuditResults()

    datasets = load_datasets(processed_dir)

    print("Voyager - H2 Dataset Leakage Audit")

    print("\n========== DATASET OVERVIEW ==========")

    print(
        "Total feature rows:",
        sum(len(df) for df in datasets.values()),
    )

    audit_structure(datasets, results)

    audit_split_isolation(datasets, results)

    audit_features(datasets, results)

    audit_observations(datasets, results)

    missing_by_run = audit_ground_truth(
        datasets,
        fraudzen_root,
        config_path,
        results,
    )

    investigate_missing_fraud(
        missing_by_run,
        config_path,
        results,
    )

    subscriber_valid = audit_subscribers(
        datasets, results
    )

    audit_data_volume(datasets, results)

    if subscriber_valid and results.failed == 0:

        audit_exact_copies(datasets, results)

        print(
            "\n========== EVALUATION POPULATIONS =========="
        )

        print(
            build_population_summary(datasets).to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    audit_legacy_dataset(
        datasets,
        legacy_dir,
        results,
    )

    results.summary()

    return results


# =========================================================
# 11. COMMAND-LINE ENTRY POINT
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the Voyager H2 dataset-level "
            "leakage and integrity audit."
        )
    )

    parser.add_argument(
        "--fraudzen-root",
        type=Path,
        required=True,
        help="Path to the raw FraudZen_Cdrs folder.",
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
    )

    parser.add_argument(
        "--legacy-dir",
        type=Path,
        default=None,
        help="Previous processed dataset for exposure checks.",
    )

    args = parser.parse_args()

    results = run_audit(
        fraudzen_root=args.fraudzen_root,
        processed_dir=args.processed_dir,
        config_path=args.config,
        legacy_dir=args.legacy_dir,
    )

    # Nonzero exit code if any integrity check fails.
    return 1 if results.failed else 0


if __name__ == "__main__":

    raise SystemExit(main())
