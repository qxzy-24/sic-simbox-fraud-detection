from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from src.data.extract import load_config


def _compute_run_graph_features(
    run_df: pd.DataFrame,
    windows_hours: list[int],
) -> pd.DataFrame:
    """Compute leak-free caller-callee graph features within a single run_id."""
    ordered = run_df.sort_values("timestamp", kind="mergesort").copy()
    ts_arr = ordered["timestamp"].to_numpy()
    caller_arr = ordered["caller_id"].astype(str).to_numpy()
    callee_arr = ordered["callee_id"].astype(str).to_numpy()
    sim_arr = ordered["sim_id"].astype(str).to_numpy()

    n = len(ordered)
    out_degree_cum = np.zeros(n, dtype=float)
    in_degree_cum = np.zeros(n, dtype=float)
    uniq_out_callees_cum = np.zeros(n, dtype=int)
    uniq_in_callers_cum = np.zeros(n, dtype=int)
    reciprocal_pairs_cum = np.zeros(n, dtype=int)

    # Track outgoing targets and incoming sources per node up to current index
    out_counts: dict[tuple[str, str], int] = {}
    in_counts: dict[tuple[str, str], int] = {}
    node_out_targets: dict[str, set[str]] = {}
    node_in_sources: dict[str, set[str]] = {}
    node_out_total: dict[str, int] = {}
    node_in_total: dict[str, int] = {}

    for i in range(n):
        u = caller_arr[i]
        v = callee_arr[i]

        out_counts[(u, v)] = out_counts.get((u, v), 0) + 1
        in_counts[(v, u)] = in_counts.get((v, u), 0) + 1

        node_out_targets.setdefault(u, set()).add(v)
        node_in_sources.setdefault(v, set()).add(u)

        node_out_total[u] = node_out_total.get(u, 0) + 1
        node_in_total[v] = node_in_total.get(v, 0) + 1

        # Evaluate graph stats from the perspective of sim_id on this row
        s = sim_arr[i]
        out_tot = node_out_total.get(s, 0)
        in_tot = node_in_total.get(s, 0)
        out_set = node_out_targets.get(s, set())
        in_set = node_in_sources.get(s, set())

        out_degree_cum[i] = float(out_tot)
        in_degree_cum[i] = float(in_tot)
        uniq_out_callees_cum[i] = len(out_set)
        uniq_in_callers_cum[i] = len(in_set)
        reciprocal_pairs_cum[i] = len(out_set.intersection(in_set))

    res = pd.DataFrame(index=ordered.index)
    res["graph_out_calls_cum"] = out_degree_cum
    res["graph_in_calls_cum"] = in_degree_cum
    res["graph_uniq_callees_cum"] = uniq_out_callees_cum
    res["graph_uniq_callers_cum"] = uniq_in_callers_cum
    res["graph_reciprocal_peers_cum"] = reciprocal_pairs_cum
    res["graph_reciprocity_ratio_cum"] = np.where(
        uniq_out_callees_cum > 0,
        reciprocal_pairs_cum / uniq_out_callees_cum,
        0.0,
    )
    res["graph_out_in_ratio_cum"] = np.where(
        (out_degree_cum + in_degree_cum) > 0,
        out_degree_cum / (out_degree_cum + in_degree_cum),
        0.0,
    )

    # Time-windowed unique outgoing callees for the row's sim_id over [t - w*1h, t]
    for w in windows_hours:
        delta = np.timedelta64(w, "h")
        win_uniq_callees = np.ones(n, dtype=int)
        for i in range(n):
            s = sim_arr[i]
            cutoff = ts_arr[i] - delta
            mask = (
                (ts_arr[: i + 1] >= cutoff)
                & (ts_arr[: i + 1] <= ts_arr[i])
                & (caller_arr[: i + 1] == s)
            )
            callees_in_win = callee_arr[: i + 1][mask]
            win_uniq_callees[i] = max(1, int(np.unique(callees_in_win).size))
        res[f"graph_uniq_callees_{w}h"] = win_uniq_callees

    return res


def build_graph_features(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Compute leak-free caller-callee graph features grouped per run_id."""
    required = ["run_id", "sim_id", "caller_id", "callee_id", "timestamp"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for graph features: {missing}")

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

    blocks: list[pd.DataFrame] = []
    for _, run_grp in work.groupby("run_id", sort=False):
        blocks.append(_compute_run_graph_features(run_grp, windows))

    graph_df = pd.concat(blocks, axis=0)
    return work.join(graph_df)
