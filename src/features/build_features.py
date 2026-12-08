from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

from src.features.sim_graph_features import build_sim_graph_features
from src.features.traffic_mobility import (
    OUT_KEYS,
    _resolve_windows,
    build_traffic_mobility_features,
)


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
