from pathlib import Path
import random
from typing import Optional, Union

import pandas as pd

from src.data.extract import load_config


def assign_run_splits(
    run_ids,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_seed: int = 42,
) -> dict[str, str]:
    """Assign each unique run_id to 'train', 'validation', or 'test' reproducibly."""
    total = train_fraction + validation_fraction + test_fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split fractions must sum to 1.0, got {total} "
            f"({train_fraction}, {validation_fraction}, {test_fraction})."
        )

    unique_runs = sorted({str(r).strip() for r in run_ids if pd.notna(r) and str(r).strip()})
    if not unique_runs:
        raise ValueError("No valid run_id values found to split.")

    rng = random.Random(random_seed)
    shuffled = list(unique_runs)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 1:
        return {shuffled[0]: "train"}
    if n == 2:
        return {shuffled[0]: "train", shuffled[1]: "validation"}

    n_train = max(1, int(n * train_fraction))
    n_val = max(1, int(n * validation_fraction)) if n >= 3 else 0
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    split_map: dict[str, str] = {}
    for run_id in shuffled[:n_train]:
        split_map[run_id] = "train"
    for run_id in shuffled[n_train : n_train + n_val]:
        split_map[run_id] = "validation"
    for run_id in shuffled[n_train + n_val :]:
        split_map[run_id] = "test"

    # Ensure every split is non-empty when we have at least 3 runs
    splits_present = set(split_map.values())
    if n >= 3 and "test" not in splits_present:
        split_map[shuffled[-1]] = "test"

    return split_map


def split_by_run(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    group_column: Optional[str] = None,
    train_fraction: Optional[float] = None,
    validation_fraction: Optional[float] = None,
    test_fraction: Optional[float] = None,
    random_seed: Optional[int] = None,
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

    run_to_split = assign_run_splits(
        df[col],
        train_fraction=train_frac,
        validation_fraction=val_frac,
        test_fraction=test_frac,
        random_seed=seed,
    )

    out = df.copy()
    out["split"] = out[col].astype(str).str.strip().map(run_to_split)
    return out
