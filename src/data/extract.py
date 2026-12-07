from pathlib import Path
from typing import Optional, Union

import pandas as pd
import yaml


DEFAULT_CALL_KEYS = [
    "caller_id",
    "callee_id",
    "timestamp",
    "duration_seconds",
    "cell_id",
]

FRAUDZEN_TS_FORMAT = "%d-%m-%Y %H:%M:%S"

FRAUDZEN_TRUE_COLUMNS = [
    "timestamp",
    "CDR_type",
    "src_number",
    "src_imei",
    "initial_src_cellId",
    "current_src_cellId",
    "dst_number",
    "dst_imei",
    "initial_dst_cellId",
    "current_dst_cellId",
    "duration",
    "size",
]


def load_config(config_path: Union[str, Path] = "configs/config.yaml") -> dict:
    """Load project YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def _clean_phone(series: pd.Series) -> pd.Series:
    """Normalize phone/SIM identifiers consistently across CDRs and label files."""
    return series.astype(str).str.strip().str.lstrip("+")


def _normalize_types(
    df: pd.DataFrame,
    timestamp_format: Optional[str] = None,
) -> pd.DataFrame:
    """Normalize IDs, timestamps, and numeric fields into canonical types."""
    out = df.drop_duplicates().reset_index(drop=True)

    for id_col in ["run_id", "sim_id", "caller_id", "callee_id", "cell_id"]:
        if id_col in out.columns:
            out[id_col] = out[id_col].astype(str).str.strip()

    if "timestamp" in out.columns:
        if timestamp_format:
            out["timestamp"] = pd.to_datetime(
                out["timestamp"], format=timestamp_format, errors="coerce", utc=True
            )
        else:
            out["timestamp"] = pd.to_datetime(
                out["timestamp"], errors="coerce", utc=True
            )

    if "duration_seconds" in out.columns:
        out["duration_seconds"] = pd.to_numeric(out["duration_seconds"], errors="coerce")

    if "is_fraud" in out.columns:
        out["is_fraud"] = pd.to_numeric(out["is_fraud"], errors="coerce").fillna(0).astype(int)

    return out


def extract_calls(
    csv_path: Optional[Union[str, Path]] = None,
    config_path: Union[str, Path] = "configs/config.yaml",
    use_sample: bool = False,
    required_keys: Optional[list[str]] = None,
    sep: str = ",",
) -> pd.DataFrame:
    """Load call records from CSV/TSV, validate columns from config.yaml, and clean types."""
    cfg = load_config(config_path)
    paths_cfg = cfg.get("paths", {})
    col_map: dict[str, str] = cfg.get("source_columns", {})

    if csv_path is None:
        key = "sample_data" if use_sample else "raw_data"
        if key not in paths_cfg:
            raise KeyError(f"Missing '{key}' under 'paths' in {config_path}")
        csv_path = paths_cfg[key]

    data_path = Path(csv_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Call data file not found: {data_path}")

    df = pd.read_csv(data_path, sep=sep)

    keys_to_check = required_keys if required_keys is not None else DEFAULT_CALL_KEYS
    renamed_preview = df.rename(
        columns={v: k for k, v in col_map.items() if v in df.columns}
    )
    missing_cols = [
        col_map[k]
        for k in keys_to_check
        if k in col_map and col_map[k] not in df.columns and k not in renamed_preview.columns
    ]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in {data_path}: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    rename_map = {
        src_col: canon_name
        for canon_name, src_col in col_map.items()
        if src_col in df.columns and src_col != canon_name
    }
    df = df.rename(columns=rename_map)
    return _normalize_types(df)


def extract_labels(
    labels_path: Union[str, Path] = "data/sample/sim_labels.csv",
    config_path: Union[str, Path] = "configs/config.yaml",
) -> pd.DataFrame:
    """Load SIM labels table and standardize key columns."""
    cfg = load_config(config_path)
    col_map: dict[str, str] = cfg.get("source_columns", {})
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")

    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    rename_map = {
        src_col: canon_name
        for canon_name, src_col in col_map.items()
        if src_col in df.columns and src_col != canon_name
    }
    df = df.rename(columns=rename_map)

    if "run_id" in df.columns:
        df["run_id"] = df["run_id"].astype(str).str.strip()
    if "sim_id" in df.columns:
        df["sim_id"] = _clean_phone(df["sim_id"])

    if "is_fraud" in df.columns:
        df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")

    return df


def load_fraud_users(fraud_users_path: Union[str, Path]) -> set[str]:
    """Read fraudulent SIM phone numbers from fraudulentUsers.txt (normalized without '+')."""
    path = Path(fraud_users_path)
    if not path.exists():
        return set()
    tokens: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        for part in line.replace(",", " ").split():
            cleaned = part.strip().lstrip("+")
            if cleaned:
                tokens.add(cleaned)
    return tokens


def _read_fraudzen_trace(trace_path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Read a FraudZen trace file with space-separated date and time tokens."""
    cols = ["date_part", "time_part"] + FRAUDZEN_TRUE_COLUMNS[1:]
    df = pd.read_csv(
        trace_path,
        sep=r"\s+",
        engine="python",
        header=None,
        skiprows=1,
        names=cols,
        index_col=False,
        nrows=nrows,
    )
    df["timestamp"] = (
        df["date_part"].astype(str).str.strip()
        + " "
        + df["time_part"].astype(str).str.strip()
    )
    return df.drop(columns=["date_part", "time_part"])


def extract_fraudzen_scenario(
    scenario_dir: Union[str, Path],
    config_path: Union[str, Path] = "configs/config.yaml",
    trace_filename: str = "Op_1_CDRTrace.txt",
    run_id: Optional[str] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load a single FraudZen scenario folder with run_id and is_fraud labels."""
    cfg = load_config(config_path)
    col_map: dict[str, str] = cfg.get("source_columns", {})
    s_dir = Path(scenario_dir)
    trace_path = s_dir / trace_filename
    if not trace_path.exists():
        raise FileNotFoundError(f"CDR trace not found: {trace_path}")

    df = _read_fraudzen_trace(trace_path, nrows=nrows)

    direct_map = {
        col_map.get("caller_id", "src_number"): "caller_id",
        col_map.get("callee_id", "dst_number"): "callee_id",
        col_map.get("timestamp", "timestamp"): "timestamp",
        col_map.get("duration_seconds", "duration"): "duration_seconds",
        col_map.get("cell_id", "current_src_cellId"): "cell_id",
    }
    existing_rename = {src: dst for src, dst in direct_map.items() if src in df.columns}
    df = df.rename(columns=existing_rename)

    if "caller_id" not in df.columns:
        raise ValueError(
            f"Could not map caller_id in {trace_path}. Found columns: {list(df.columns)}"
        )

    fraud_users = load_fraud_users(s_dir / "fraudulentUsers.txt")
    df["run_id"] = run_id or f"{s_dir.parent.name}/{s_dir.name}"
    df["sim_id"] = _clean_phone(df["caller_id"])
    df["is_fraud"] = df["sim_id"].isin(fraud_users).astype(int)

    return _normalize_types(df, timestamp_format=FRAUDZEN_TS_FORMAT)


def extract_fraudzen_dataset(
    fraudzen_root: Optional[Union[str, Path]] = None,
    config_path: Union[str, Path] = "configs/config.yaml",
    trace_filename: str = "Op_1_CDRTrace.txt",
    nrows_per_scenario: Optional[int] = None,
    max_scenarios: Optional[int] = None,
) -> pd.DataFrame:
    """Load multiple FraudZen scenario folders as separate runs."""
    cfg = load_config(config_path)
    root = Path(fraudzen_root or cfg.get("paths", {}).get("fraudzen_root", ""))
    if not root.exists():
        raise FileNotFoundError(f"FraudZen root directory not found: {root}")

    trace_files = sorted(root.rglob(trace_filename))
    if max_scenarios is not None:
        trace_files = trace_files[:max_scenarios]

    frames: list[pd.DataFrame] = []
    for trace_path in trace_files:
        scenario_dir = trace_path.parent
        rel_run_id = str(scenario_dir.relative_to(root))
        frames.append(
            extract_fraudzen_scenario(
                scenario_dir=scenario_dir,
                config_path=config_path,
                trace_filename=trace_filename,
                run_id=rel_run_id,
                nrows=nrows_per_scenario,
            )
        )

    if not frames:
        raise FileNotFoundError(f"No '{trace_filename}' files found under {root}")

    return pd.concat(frames, ignore_index=True)
