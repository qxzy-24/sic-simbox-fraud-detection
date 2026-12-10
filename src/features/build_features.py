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


def build_processed_dataset(
    df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
    local_prefix: Optional[str] = None,
    run_hours: Optional[int] = 24,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Build final per-(run_id, sim_id, window_hours) dataset with metadata and labels."""
    features = build_features(
        df=df,
        config_path=config_path,
        windows_hours=windows_hours,
        local_prefix=local_prefix,
        run_hours=run_hours,
    )
    if features.empty:
        return features.assign(
            fraud_label=pd.Series(dtype="int64"),
            split=pd.Series(dtype="object"),
            first_activity=pd.Series(dtype="datetime64[ns, UTC]"),
            run_end=pd.Series(dtype="datetime64[ns, UTC]"),
            observed_hours=pd.Series(dtype="float64"),
            is_window_complete=pd.Series(dtype="bool"),
        )

    work = df.copy()
    if "run_id" in work.columns:
        work["run_id"] = work["run_id"].astype(str).str.strip()
    if "timestamp" in work.columns:
        work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    if run_hours is not None and run_hours > 0 and "run_id" in work.columns and "timestamp" in work.columns:
        work = cap_run_duration_hours(work, max_hours=float(run_hours))

    # Build clean per-(run_id, sim_id) activity timestamps across caller/callee roles
    role_frames: list[pd.DataFrame] = []
    if "caller_id" in work.columns:
        role_frames.append(
            pd.DataFrame(
                {
                    "run_id": work["run_id"],
                    "sim_id": _clean_id(work["caller_id"]),
                    "timestamp": work["timestamp"],
                }
            )
        )
    if "callee_id" in work.columns:
        role_frames.append(
            pd.DataFrame(
                {
                    "run_id": work["run_id"],
                    "sim_id": _clean_id(work["callee_id"]),
                    "timestamp": work["timestamp"],
                }
            )
        )
    if not role_frames and "sim_id" in work.columns:
        role_frames.append(
            pd.DataFrame(
                {
                    "run_id": work["run_id"],
                    "sim_id": _clean_id(work["sim_id"]),
                    "timestamp": work["timestamp"],
                }
            )
        )

    if role_frames:
        activity = pd.concat(role_frames, ignore_index=True).dropna(subset=["timestamp"])
        if local_prefix:
            activity = activity[activity["sim_id"].str.startswith(local_prefix)]
        sim_anchors = (
            activity.groupby(["run_id", "sim_id"], as_index=False)["timestamp"]
            .min()
            .rename(columns={"timestamp": "first_activity"})
        )
    else:
        sim_anchors = pd.DataFrame(columns=["run_id", "sim_id", "first_activity"])

    run_ends = (
        work.dropna(subset=["run_id", "timestamp"])
        .groupby("run_id", as_index=False)["timestamp"]
        .max()
        .rename(columns={"timestamp": "run_end"})
    )

    # Resolve fraud_label per (run_id, sim_id)
    fraud_map_df = pd.DataFrame(columns=["run_id", "sim_id", "fraud_label"])
    if labels_df is not None and not labels_df.empty:
        lbl = labels_df.copy()
        lbl["run_id"] = lbl["run_id"].astype(str).str.strip()
        lbl["sim_id"] = _clean_id(lbl["sim_id"])
        target_col = "fraud_label" if "fraud_label" in lbl.columns else "is_fraud"
        lbl["fraud_label"] = pd.to_numeric(lbl[target_col], errors="coerce").fillna(0).astype(int)
        fraud_map_df = (
            lbl.groupby(["run_id", "sim_id"], as_index=False)["fraud_label"]
            .max()
        )
    elif "is_fraud" in work.columns:
        id_source = "sim_id" if "sim_id" in work.columns else "caller_id"
        if id_source in work.columns:
            tmp = pd.DataFrame(
                {
                    "run_id": work["run_id"],
                    "sim_id": _clean_id(work[id_source]),
                    "fraud_label": pd.to_numeric(work["is_fraud"], errors="coerce").fillna(0).astype(int),
                }
            )
            fraud_map_df = tmp.groupby(["run_id", "sim_id"], as_index=False)["fraud_label"].max()

    # Assign run-level train/validation/test split from config
    cfg = load_config(config_path)
    split_cfg = cfg.get("split", {})
    run_to_split = assign_run_splits(
        features["run_id"].unique(),
        train_fraction=float(split_cfg.get("train_fraction", 0.70)),
        validation_fraction=float(split_cfg.get("validation_fraction", 0.15)),
        test_fraction=float(split_cfg.get("test_fraction", 0.15)),
        random_seed=int(cfg.get("random_seed", 42)),
    )

    out = features.merge(sim_anchors, on=["run_id", "sim_id"], how="left")
    out = out.merge(run_ends, on="run_id", how="left")
    out = out.merge(fraud_map_df, on=["run_id", "sim_id"], how="left")
    out["fraud_label"] = pd.to_numeric(out["fraud_label"], errors="coerce").fillna(0).astype(int)
    out["split"] = out["run_id"].map(lambda r: run_to_split.get(_normalize_run_id(r)))

    # Incomplete window tracking: when a SIM starts late in a capped run, its window may hit run_end early
    avail_hours = ((out["run_end"] - out["first_activity"]).dt.total_seconds() / 3600.0).clip(lower=0.0)
    win_hours_num = out["window_hours"].astype(float)
    out["observed_hours"] = avail_hours.where(avail_hours < win_hours_num, win_hours_num)
    out["is_window_complete"] = (out["run_end"] - out["first_activity"]) >= pd.to_timedelta(
        win_hours_num, unit="h"
    )

    if output_path is not None:
        save_dataframe(out, output_path)

    return out.sort_values(OUT_KEYS).reset_index(drop=True)
