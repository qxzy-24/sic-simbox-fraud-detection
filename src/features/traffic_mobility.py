from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from src.data.extract import load_config


def _compute_sim_run_features(
    grp: pd.DataFrame,
    windows_hours: list[int],
) -> pd.DataFrame:
    """Compute leak-free rolling traffic and cell-tower mobility features for one (run_id, sim_id)."""
    g = grp.sort_values("timestamp", kind="mergesort").reset_index()
    # Preserve original DataFrame index so features align back cleanly
    orig_idx = g["index"]

    ts = g["timestamp"]
    dur = pd.to_numeric(g["duration_seconds"], errors="coerce").fillna(0.0)
    callee = g["callee_id"].astype(str)
    cell = g["cell_id"].astype(str)
    is_night = ts.dt.hour.between(0, 5, inclusive="both").astype(float)

    prev_cell = cell.shift(1)
    cell_switch = ((prev_cell.notna()) & (cell != prev_cell)).astype(float)
    sec_since_prev = ts.diff().dt.total_seconds().fillna(-1.0)

    out = pd.DataFrame(index=g.index)
    out["_orig_index"] = orig_idx
    out["sec_since_prev_event"] = sec_since_prev
    out["cell_changed"] = cell_switch

    # Use a DatetimeIndex with a monotonic tie-breaker offset only if needed for rolling window lookups
    idx_df = pd.DataFrame(
        {
            "dur": dur.to_numpy(dtype=float),
            "night": is_night.to_numpy(dtype=float),
            "switch": cell_switch.to_numpy(dtype=float),
        },
        index=pd.DatetimeIndex(ts),
    )

    for w in windows_hours:
        win = f"{w}h"
        roll = idx_df.rolling(win, closed="both")

        counts = roll["dur"].count().to_numpy(dtype=float)
        dur_sum = roll["dur"].sum().to_numpy(dtype=float)
        night_sum = roll["night"].sum().to_numpy(dtype=float)
        switch_sum = roll["switch"].sum().to_numpy(dtype=float)

        # Unique callees and unique cell towers within [t - win, t]
        ts_arr = ts.to_numpy()
        delta = np.timedelta64(w, "h")
        callees_arr = callee.to_numpy()
        cells_arr = cell.to_numpy()

        uniq_callees = np.empty(len(g), dtype=int)
        uniq_cells = np.empty(len(g), dtype=int)
        left = 0
        for i in range(len(g)):
            cutoff = ts_arr[i] - delta
            while left < i and ts_arr[left] < cutoff:
                left += 1
            uniq_callees[i] = np.unique(callees_arr[left : i + 1]).size
            uniq_cells[i] = np.unique(cells_arr[left : i + 1]).size

        out[f"call_count_{w}h"] = counts
        out[f"total_duration_{w}h"] = dur_sum
        out[f"mean_duration_{w}h"] = np.where(counts > 0, dur_sum / counts, 0.0)
        out[f"unique_callees_{w}h"] = uniq_callees
        out[f"night_call_share_{w}h"] = np.where(counts > 0, night_sum / counts, 0.0)
        out[f"unique_cells_{w}h"] = uniq_cells
        out[f"cell_switches_{w}h"] = switch_sum

    out = out.set_index("_orig_index")
    return out


def build_traffic_mobility_features(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Add rolling 1h/6h/24h traffic and mobility features per (run_id, sim_id)."""
    required = ["run_id", "sim_id", "callee_id", "timestamp", "duration_seconds", "cell_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for traffic/mobility features: {missing}")

    if windows_hours is None:
        cfg = load_config(config_path)
        windows_hours = cfg.get("evaluation", {}).get("windows_hours", [1, 6, 24])

    windows = sorted({int(h) for h in windows_hours if int(h) > 0})
    if not windows:
        raise ValueError("At least one positive window hour must be provided.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    work = work.dropna(subset=["timestamp"]).copy()

    if work.empty:
        return work

    feature_blocks: list[pd.DataFrame] = []
    for _, grp in work.groupby(["run_id", "sim_id"], sort=False):
        feature_blocks.append(_compute_sim_run_features(grp, windows))

    feat_df = pd.concat(feature_blocks, axis=0)
    result = work.join(feat_df)
    return result
