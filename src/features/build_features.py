from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

from src.data.extract import load_config
from src.data.split import _normalize_run_id, assign_run_splits, cap_run_duration_hours
from src.features.sim_graph_features import build_sim_graph_features
from src.features.traffic_mobility import (
    OUT_KEYS,
    _clean_id,
    _resolve_windows,
    build_traffic_mobility_features,
)
from src.utils.io import save_dataframe


def build_features(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
    local_prefix: Optional[str] = None,
    run_hours: Optional[int] = 24,
) -> pd.DataFrame:
    """Combine traffic/mobility and SIM graph features on (run_id, sim_id, window_hours)."""
    windows = _resolve_windows(config_path, windows_hours)

    if df.empty:
        return pd.DataFrame(columns=OUT_KEYS)

    tm_df = build_traffic_mobility_features(
        df=df,
        config_path=config_path,
        windows_hours=windows,
        local_prefix=local_prefix,
        run_hours=run_hours,
    )
    graph_df = build_sim_graph_features(
        records=df,
        windows_hours=windows,
        local_prefix=local_prefix,
        run_hours=run_hours,
    )

    overlap_cols = [c for c in graph_df.columns if c in tm_df.columns and c not in OUT_KEYS]
    graph_clean = graph_df.drop(columns=overlap_cols)

    combined = pd.merge(
        tm_df,
        graph_clean,
        on=OUT_KEYS,
        how="outer",
    )
    return combined.sort_values(OUT_KEYS).reset_index(drop=True)


def add_window_metadata(
    features: pd.DataFrame,
    records: pd.DataFrame,
    run_hours: Optional[int] = 24,
    local_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Add first_activity, run_end, observed_hours and is_window_complete without dropping rows.

    first_activity is the SIM's first record on either side, run_end the run's last record
    within its first run_hours, and observed_hours the part of the window between them.
    """
    if features.empty:
        return features.assign(
            first_activity=pd.Series(dtype="datetime64[ns, UTC]"),
            run_end=pd.Series(dtype="datetime64[ns, UTC]"),
            observed_hours=pd.Series(dtype="float64"),
            is_window_complete=pd.Series(dtype="bool"),
        )

    work = records.copy()
    work["run_id"] = work["run_id"].astype(str).str.strip()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    if run_hours is not None and run_hours > 0:
        work = cap_run_duration_hours(work, max_hours=float(run_hours))

    sides = [
        pd.DataFrame({"run_id": work["run_id"], "sim_id": _clean_id(work[col]), "timestamp": work["timestamp"]})
        for col in ("caller_id", "callee_id", "sim_id")
        if col in work.columns
    ]
    activity = pd.concat(sides, ignore_index=True).dropna(subset=["timestamp"])
    if local_prefix:
        activity = activity[activity["sim_id"].str.startswith(local_prefix)]
    first_seen = (
        activity.groupby(["run_id", "sim_id"], as_index=False)["timestamp"].min()
        .rename(columns={"timestamp": "first_activity"})
    )
    run_ends = (
        work.dropna(subset=["timestamp"]).groupby("run_id", as_index=False)["timestamp"].max()
        .rename(columns={"timestamp": "run_end"})
    )

    out = features.merge(first_seen, on=["run_id", "sim_id"], how="left").merge(run_ends, on="run_id", how="left")
    available = out["run_end"] - out["first_activity"]
    window = pd.to_timedelta(out["window_hours"].astype(float), unit="h")
    available_hours = (available.dt.total_seconds() / 3600.0).clip(lower=0.0)
    out["observed_hours"] = available_hours.where(available < window, out["window_hours"].astype(float))
    out["is_window_complete"] = available >= window
    return out


def build_processed_dataset(
    df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
    local_prefix: Optional[str] = None,
    run_hours: Optional[int] = 24,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Build the per-(run_id, sim_id, window_hours) table with window metadata, is_fraud and split.

    Labels come from labels_df (columns run_id, sim_id and is_fraud or fraud_label) or, if it
    is missing, from an is_fraud column in df. For the FraudZen folders, build_dataset.py
    does the same run by run and saves the train, validation and test files.
    """
    features = build_features(
        df=df,
        config_path=config_path,
        windows_hours=windows_hours,
        local_prefix=local_prefix,
        run_hours=run_hours,
    )
    if features.empty:
        return add_window_metadata(features, df, run_hours, local_prefix).assign(
            is_fraud=pd.Series(dtype="int64"),
            split=pd.Series(dtype="object"),
        )

    if labels_df is not None and not labels_df.empty:
        labels = labels_df.copy()
        source = "is_fraud" if "is_fraud" in labels.columns else "fraud_label"
        labels = pd.DataFrame({
            "run_id": labels["run_id"].astype(str).str.strip(),
            "sim_id": _clean_id(labels["sim_id"]),
            "is_fraud": pd.to_numeric(labels[source], errors="coerce").fillna(0).astype(int),
        })
    elif "is_fraud" in df.columns:
        id_source = "sim_id" if "sim_id" in df.columns else "caller_id"
        labels = pd.DataFrame({
            "run_id": df["run_id"].astype(str).str.strip(),
            "sim_id": _clean_id(df[id_source]),
            "is_fraud": pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int),
        })
    else:
        labels = pd.DataFrame(columns=["run_id", "sim_id", "is_fraud"])
    labels = labels.groupby(["run_id", "sim_id"], as_index=False)["is_fraud"].max()

    cfg = load_config(config_path)
    split_cfg = cfg.get("split", {})
    run_to_split = assign_run_splits(
        features["run_id"].unique(),
        train_fraction=float(split_cfg.get("train_fraction", 0.70)),
        validation_fraction=float(split_cfg.get("validation_fraction", 0.15)),
        test_fraction=float(split_cfg.get("test_fraction", 0.15)),
        random_seed=int(cfg.get("random_seed", 42)),
    )

    out = add_window_metadata(features, df, run_hours, local_prefix)
    out = out.merge(labels, on=["run_id", "sim_id"], how="left")
    out["is_fraud"] = out["is_fraud"].fillna(0).astype(int)
    out["split"] = out["run_id"].map(lambda r: run_to_split.get(_normalize_run_id(r)))
    out = out.sort_values(OUT_KEYS).reset_index(drop=True)

    if output_path is not None:
        save_dataframe(out, output_path)
    return out
