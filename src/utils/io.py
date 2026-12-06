from pathlib import Path
from typing import Union

import pandas as pd


def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_dataframe(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    """Save a DataFrame as Parquet if supported, otherwise fall back to CSV."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    try:
        df.to_parquet(out_path, index=False)
        return out_path
    except Exception:
        csv_path = out_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def load_dataframe(path: Union[str, Path]) -> pd.DataFrame:
    """Load a Parquet or CSV DataFrame from disk."""
    p = Path(path)
    if p.exists():
        if p.suffix == ".parquet":
            return pd.read_parquet(p)
        return pd.read_csv(p)
    csv_fallback = p.with_suffix(".csv")
    if csv_fallback.exists():
        return pd.read_csv(csv_fallback)
    raise FileNotFoundError(f"Could not find dataset at {p} or {csv_fallback}")
