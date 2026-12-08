from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from src.data.extract import load_config

_INVALID_CALLEE_TOKENS = {"", "nan", "none", "null", "data", "internet"}


def _is_valid_call_edge(
    caller: str,
    callee: str,
    event_type: Optional[str] = None,
) -> bool:
    if event_type is not None and event_type.strip().upper() in {"DATA", "INTERNET", "SMS", "MO-SMS", "TEXT", "MESSAGE"}:
        return False
    c_norm = caller.strip()
    d_norm = callee.strip()
    if not c_norm or not d_norm:
        return False
    if d_norm.lower() in _INVALID_CALLEE_TOKENS:
        return False
    if c_norm == d_norm:
        return False
    return True


def _compute_run_graph_features(
    run_df: pd.DataFrame,
    windows_hours: list[int],
) -> pd.DataFrame:
    """Compute leak-free caller-callee graph features within a single run_id."""
    ordered = run_df.sort_values("timestamp", kind="mergesort").copy()
    ts_arr = ordered["timestamp"].to_numpy()
    caller_arr = ordered["caller_id"].fillna("").astype(str).to_numpy()
    callee_arr = ordered["callee_id"].fillna("").astype(str).to_numpy()
    sim_arr = ordered["sim_id"].fillna("").astype(str).to_numpy()

    event_type_arr: Optional[np.ndarray] = None
    for col_candidate in ("CDR_type", "event_type", "record_type", "service_type", "call_type"):
        if col_candidate in ordered.columns:
            event_type_arr = ordered[col_candidate].fillna("").astype(str).to_numpy()
            break

    n = len(ordered)
    valid_edge = np.zeros(n, dtype=bool)
    for i in range(n):
        ev_t = event_type_arr[i] if event_type_arr is not None else None
        valid_edge[i] = _is_valid_call_edge(caller_arr[i], callee_arr[i], ev_t)

    out_degree_cum = np.zeros(n, dtype=float)
    in_degree_cum = np.zeros(n, dtype=float)
    uniq_out_callees_cum = np.zeros(n, dtype=int)
    uniq_in_callers_cum = np.zeros(n, dtype=int)
    reciprocal_pairs_cum = np.zeros(n, dtype=int)

    node_out_targets: dict[str, set[str]] = {}
    node_in_sources: dict[str, set[str]] = {}
    node_out_total: dict[str, int] = {}
    node_in_total: dict[str, int] = {}

    for i in range(n):
        if valid_edge[i]:
            u = caller_arr[i].strip()
            v = callee_arr[i].strip()
            node_out_targets.setdefault(u, set()).add(v)
            node_in_sources.setdefault(v, set()).add(u)
            node_out_total[u] = node_out_total.get(u, 0) + 1
            node_in_total[v] = node_in_total.get(v, 0) + 1

        s = sim_arr[i].strip()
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
    reciprocity_ratio = np.zeros(n, dtype=float)
    valid_reciprocity = uniq_out_callees_cum > 0
    np.divide(
        reciprocal_pairs_cum,
        uniq_out_callees_cum,
        out=reciprocity_ratio,
        where=valid_reciprocity,
    )
    res["graph_reciprocity_ratio_cum"] = reciprocity_ratio

    out_in_denom = out_degree_cum + in_degree_cum
    out_in_ratio = np.zeros(n, dtype=float)
    valid_out_in = out_in_denom > 0
    np.divide(
        out_degree_cum,
        out_in_denom,
        out=out_in_ratio,
        where=valid_out_in,
    )
    res["graph_out_in_ratio_cum"] = out_in_ratio

    # O(n) sliding-window unique outgoing callees for each row's sim_id over [t - w*1h, t]
    for w in windows_hours:
        delta = np.timedelta64(w, "h")
        win_uniq_callees = np.zeros(n, dtype=int)
        caller_callee_counts: dict[str, dict[str, int]] = {}
        left = 0

        for right in range(n):
            if valid_edge[right]:
                u = caller_arr[right].strip()
                v = callee_arr[right].strip()
                c_map = caller_callee_counts.setdefault(u, {})
                c_map[v] = c_map.get(v, 0) + 1

            cutoff = ts_arr[right] - delta
            while left <= right and ts_arr[left] < cutoff:
                if valid_edge[left]:
                    u_old = caller_arr[left].strip()
                    v_old = callee_arr[left].strip()
                    c_map_old = caller_callee_counts.get(u_old)
                    if c_map_old is not None and v_old in c_map_old:
                        new_cnt = c_map_old[v_old] - 1
                        if new_cnt > 0:
                            c_map_old[v_old] = new_cnt
                        else:
                            del c_map_old[v_old]
                            if not c_map_old:
                                del caller_callee_counts[u_old]
                left += 1

            s = sim_arr[right].strip()
            win_uniq_callees[right] = len(caller_callee_counts.get(s, {}))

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
