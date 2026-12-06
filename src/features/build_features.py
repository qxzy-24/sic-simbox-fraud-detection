from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

from src.data.extract import load_config
from src.features.graph_features import build_graph_features
from src.features.traffic_mobility import build_traffic_mobility_features


def build_features(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Assemble traffic/mobility and caller-callee graph features without duplicate columns."""
    if df.empty:
        return df.copy()

    tm_df = build_traffic_mobility_features(
        df=df,
        config_path=config_path,
        windows_hours=windows_hours,
    )
    graph_df = build_graph_features(
        df=df,
        config_path=config_path,
        windows_hours=windows_hours,
    )

    new_graph_cols = [c for c in graph_df.columns if c not in tm_df.columns]
    combined = tm_df.join(graph_df[new_graph_cols])
    return combined
