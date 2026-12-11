from pathlib import Path
import hashlib
import random
import re
from typing import Iterable, Optional, Union

import pandas as pd

from src.data.extract import load_config

_VARIANT_SUFFIX_RE = re.compile(r"^(?P<base>.+?)_(?P<idx>\d+)$")


def _normalize_run_id(run_id: object) -> Optional[str]:
    if pd.isna(run_id):
        return None
    cleaned = str(run_id).strip()
    return cleaned if cleaned else None


def infer_scenario_family(run_id: str) -> str:
    """Infer a scenario family name from a run_id string."""
    normalized = run_id.strip().replace("\\", "/")
    head = normalized.split("/", 1)[0] if "/" in normalized else normalized

    match = _VARIANT_SUFFIX_RE.match(head)
    base_name = match.group("base") if match else head

    for known_family in ("advanced_traffic", "advanced_social"):
        if base_name.startswith(known_family):
            return known_family

    parts = base_name.split("_")
    if len(parts) >= 2 and parts[0] in {"advanced", "basic", "normal", "baseline", "simbox"}:
        return f"{parts[0]}_{parts[1]}"
    return base_name


def _build_equivalence_groups(unique_runs: list[str]) -> dict[str, str]:
    """Group near-identical run variants (e.g. name, name_3, name_4, name_5) together."""
    run_set = set(unique_runs)
    parent: dict[str, str] = {r: r for r in unique_runs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_base: dict[str, list[str]] = {}
    for r in unique_runs:
        match = _VARIANT_SUFFIX_RE.match(r)
        base = match.group("base") if match else r
        by_base.setdefault(base, []).append(r)

    for base, members in by_base.items():
        has_base = base in run_set
        has_variants = any(_VARIANT_SUFFIX_RE.match(m) for m in members)
        if (has_base and has_variants) or len(members) > 1:
            anchor = base if has_base else sorted(members)[0]
            for m in members:
                union(anchor, m)

    return {r: find(r) for r in unique_runs}


def _allocate_counts(
    n_items: int, train_fraction: float, val_fraction: float, test_fraction: float
) -> tuple[int, int, int]:
    """Compute (n_train, n_val, n_test) for a stratum of size n_items."""
    if n_items <= 0:
        return 0, 0, 0
    if n_items == 1:
        return 1, 0, 0
    if n_items == 2:
        return 1, 1, 0

    raw_train = n_items * train_fraction
    raw_val = n_items * val_fraction
    raw_test = n_items * test_fraction

    n_train = int(raw_train)
    n_val = int(raw_val)
    n_test = int(raw_test)

    if n_items >= 3:
        if n_val == 0 and raw_val > 0:
            n_val = 1
        if n_test == 0 and raw_test > 0:
            n_test = 1

    while n_train + n_val + n_test > n_items:
        if n_train > max(1, n_items - 2):
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        elif n_train > 1:
            n_train -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            n_test -= 1

    remainder = n_items - (n_train + n_val + n_test)
    if remainder > 0:
        fracs = sorted(
            [
                (raw_train - int(raw_train), "train"),
                (raw_val - int(raw_val), "validation"),
                (raw_test - int(raw_test), "test"),
            ],
            key=lambda item: item[0],
            reverse=True,
        )
        for i in range(remainder):
            bucket = fracs[i % 3][1]
            if bucket == "train":
                n_train += 1
            elif bucket == "validation":
                n_val += 1
            else:
                n_test += 1

    return n_train, n_val, n_test


def assign_run_splits(
    run_ids: Iterable[object],
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_seed: int = 42,
    run_to_family: Optional[dict[str, str]] = None,
    run_weights: Optional[dict[str, int]] = None,
) -> dict[str, str]:
    """Assign each unique run_id to 'train', 'validation', or 'test' reproducibly."""
    total = train_fraction + validation_fraction + test_fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split fractions must sum to 1.0, got {total} "
            f"({train_fraction}, {validation_fraction}, {test_fraction})."
        )

    unique_runs = sorted({norm for r in run_ids if (norm := _normalize_run_id(r)) is not None})
    if not unique_runs:
        raise ValueError("No valid run_id values found to split.")

    group_root = _build_equivalence_groups(unique_runs)
    groups: dict[str, list[str]] = {}
    for r in unique_runs:
        groups.setdefault(group_root[r], []).append(r)

    group_size = {
        root: sum(max(1, int(run_weights.get(m, 1))) for m in members)
        if run_weights
        else len(members)
        for root, members in groups.items()
    }
    total_units = sum(group_size.values())

    raw_targets = {
        "train": total_units * train_fraction,
        "validation": total_units * validation_fraction,
        "test": total_units * test_fraction,
    }
    targets = {k: int(v) for k, v in raw_targets.items()}
    rem = total_units - sum(targets.values())
    for k, _ in sorted(
        ((k, raw_targets[k] - targets[k]) for k in targets),
        key=lambda item: item[1],
        reverse=True,
    )[:rem]:
        targets[k] += 1

    family_to_groups: dict[str, list[str]] = {}
    for root, members in sorted(groups.items()):
        fam = (
            run_to_family.get(members[0])
            if run_to_family and members[0] in run_to_family
            else infer_scenario_family(members[0])
        ) or "default"
        family_to_groups.setdefault(fam, []).append(root)

    # Give every family its own share of validation and test runs, so no family fills a split
    # just because it comes last. Train gets the rest of each family.
    rng = random.Random(random_seed)
    families = sorted(family_to_groups)
    fam_units = {fam: sum(group_size[g] for g in family_to_groups[fam]) for fam in families}
    held_out = {"validation": validation_fraction, "test": test_fraction}
    fam_targets = {fam: {"validation": 0, "test": 0} for fam in families}
    tie_order = {fam: rng.random() for fam in families}
    for split_name, fraction in held_out.items():
        raw = {fam: fam_units[fam] * fraction for fam in families}
        for fam in families:
            fam_targets[fam][split_name] = int(raw[fam])
            if len(family_to_groups[fam]) >= 3:
                fam_targets[fam][split_name] = max(1, fam_targets[fam][split_name])
        leftover = targets[split_name] - sum(fam_targets[fam][split_name] for fam in families)
        by_remainder = sorted(families, key=lambda f: (raw[f] - int(raw[f]), tie_order[f]), reverse=True)
        for fam in by_remainder:
            if leftover <= 0:
                break
            room = fam_units[fam] - 1 - sum(fam_targets[fam].values())   # keep at least one run in train
            if room > 0:
                fam_targets[fam][split_name] += 1
                leftover -= 1

    group_to_split: dict[str, str] = {}
    for fam in families:
        fam_groups = sorted(family_to_groups[fam])
        rng.shuffle(fam_groups)
        fam_groups.sort(key=lambda g: group_size[g], reverse=True)   # big variant groups first, into train
        room = {
            "validation": fam_targets[fam]["validation"],
            "test": fam_targets[fam]["test"],
            "train": fam_units[fam] - sum(fam_targets[fam].values()),
        }
        for g in fam_groups:
            fits = [s for s in ("validation", "test", "train") if room[s] >= group_size[g]]
            best_split = max(fits, key=lambda s: room[s]) if fits else "train"
            group_to_split[g] = best_split
            room[best_split] -= group_size[g]

    run_to_split: dict[str, str] = {}
    for root, members in groups.items():
        assigned = group_to_split[root]
        for member in members:
            run_to_split[member] = assigned

    return run_to_split


def cap_run_duration_hours(
    df: pd.DataFrame,
    max_hours: float = 24.0,
    group_column: str = "run_id",
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """Keep only rows within the first `max_hours` of each run's earliest timestamp."""
    if max_hours is None or max_hours <= 0 or df.empty:
        return df.copy()
    if group_column not in df.columns or timestamp_column not in df.columns:
        return df.copy()

    ts = pd.to_datetime(df[timestamp_column], errors="coerce", utc=True)
    valid_ts = ts.dropna()
    if valid_ts.empty:
        return df.copy()

    run_starts = ts.groupby(df[group_column], dropna=False).transform("min")
    cutoff = run_starts + pd.Timedelta(hours=float(max_hours))
    keep_mask = ts.isna() | (ts <= cutoff)
    return df.loc[keep_mask].copy()


def split_by_run(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    group_column: Optional[str] = None,
    train_fraction: Optional[float] = None,
    validation_fraction: Optional[float] = None,
    test_fraction: Optional[float] = None,
    random_seed: Optional[int] = None,
    family_column: Optional[str] = None,
    max_run_hours: Optional[float] = None,
) -> pd.DataFrame:
    """Return a copy of df with a 'split' column assigned by whole simulation run."""
    cfg = load_config(config_path)
    split_cfg = cfg.get("split", {})

    col = group_column or split_cfg.get("group_column", "run_id")
    train_frac = train_fraction if train_fraction is not None else float(split_cfg.get("train_fraction", 0.70))
    val_frac = validation_fraction if validation_fraction is not None else float(split_cfg.get("validation_fraction", 0.15))
    test_frac = test_fraction if test_fraction is not None else float(split_cfg.get("test_fraction", 0.15))
    seed = random_seed if random_seed is not None else int(cfg.get("random_seed", 42))

    if col not in df.columns:
        raise ValueError(f"Group column '{col}' not found in DataFrame. Columns: {list(df.columns)}")

    run_to_family: Optional[dict[str, str]] = None
    fam_col = family_column or split_cfg.get("family_column")
    if fam_col and fam_col in df.columns:
        run_to_family = {}
        for r_val, f_val in zip(df[col], df[fam_col]):
            norm_r = _normalize_run_id(r_val)
            if norm_r and pd.notna(f_val) and str(f_val).strip():
                run_to_family.setdefault(norm_r, str(f_val).strip())

    run_to_split = assign_run_splits(
        df[col],
        train_fraction=train_frac,
        validation_fraction=val_frac,
        test_fraction=test_frac,
        random_seed=seed,
        run_to_family=run_to_family,
    )

    out = df.copy()
    out["split"] = out[col].map(lambda v: run_to_split.get(_normalize_run_id(v)))
    cap_hours = max_run_hours if max_run_hours is not None else split_cfg.get("max_run_hours")
    if cap_hours is not None:
        ts_col = "timestamp" if "timestamp" in out.columns else cfg.get("source_columns", {}).get("timestamp", "timestamp")
        out = cap_run_duration_hours(
            out,
            max_hours=float(cap_hours),
            group_column=col,
            timestamp_column=ts_col,
        )
    return out


def assign_number_splits(
    numbers: Iterable[object],
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_seed: int = 42,
) -> dict[str, str]:
    """Give each phone number one split, decided by a seeded hash of the number.

    The same number gets the same split in every run and on every computer.
    """
    total = train_fraction + validation_fraction + test_fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}.")
    out = {}
    for number in {str(n).strip() for n in numbers if pd.notna(n)}:
        digest = hashlib.sha256(f"{random_seed}:{number}".encode("utf-8")).hexdigest()
        position = int(digest[:12], 16) / 16**12            # a fixed value in [0, 1)
        if position < train_fraction:
            out[number] = "train"
        elif position < train_fraction + validation_fraction:
            out[number] = "validation"
        else:
            out[number] = "test"
    return out


def keep_normal_numbers_apart(
    features: pd.DataFrame,
    number_split: dict[str, str],
    split_column: str = "split",
    target_column: str = "is_fraud",
) -> pd.DataFrame:
    """Keep validation and test normal SIMs out of training, and mark which SIMs the model has seen.

    FraudZen repeats the same normal subscribers, with the same calls, in almost every run.
    A run-level split therefore still puts the same normal SIMs in train, validation and test.

    - Train keeps a normal SIM's rows only if its number belongs to train.
    - Validation and test keep all rows. seen_in_train is True when the same number is in train,
      so results can be reported for new SIMs only (seen_in_train is False) and for all SIMs.
    - SIM-box cards are kept everywhere: they are new in every run.
    """
    numbers = features["sim_id"].astype(str).str.strip()
    is_normal = features[target_column] == 0
    belongs_elsewhere = numbers.map(number_split).ne("train")
    out = features[~((features[split_column] == "train") & is_normal & belongs_elsewhere)].copy()
    train_numbers = set(numbers[out.index][out[split_column] == "train"])
    out["seen_in_train"] = numbers[out.index].isin(train_numbers)
    return out.reset_index(drop=True)
