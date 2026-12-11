from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from src.data.extract import extract_fraudzen_scenario, load_config

CALL_TYPES = {"MOC", "I-MOC", "MTC"}
LOCAL_PREFIX = "244005"
KEYS = ["run_id", "sim_id"]
OUT_KEYS = ["run_id", "sim_id", "window_hours"]
DST_CELL_COLUMN = "current_dst_cellId"      # FraudZen: the callee's cell
MISSING_CELLS = {"", "0", "unknown", "nan", "none"}


def _clean_id(ids: pd.Series) -> pd.Series:
    return ids.astype(str).str.strip().str.lstrip("+")


def _resolve_windows(
    config_path: Union[str, Path],
    windows_hours: Optional[Iterable[int]],
) -> list[int]:
    if windows_hours is None:
        try:
            cfg = load_config(config_path)
            raw_windows = cfg.get("evaluation", {}).get("windows_hours", [1, 6, 24])
        except Exception:
            raw_windows = [1, 6, 24]
    else:
        raw_windows = list(windows_hours)

    windows = sorted({int(h) for h in raw_windows if int(h) > 0})
    if not windows:
        raise ValueError("At least one positive window hour must be provided.")
    return windows


def build_traffic_mobility_features(
    df: pd.DataFrame,
    config_path: Union[str, Path] = "configs/config.yaml",
    windows_hours: Optional[Iterable[int]] = None,
    local_prefix: Optional[str] = None,
    run_hours: Optional[int] = 24,
    night_hours: tuple[int, int] = (0, 6),
) -> pd.DataFrame:
    """Return one row per (run_id, sim_id, window_hours) aligned with sim_graph_features."""
    windows = _resolve_windows(config_path, windows_hours)

    out_cols = [
        "run_id",
        "sim_id",
        "window_hours",
        "call_count",
        "out_calls",
        "in_calls",
        "out_in_ratio",
        "total_duration_sec",
        "mean_duration_sec",
        "unique_callees",
        "unique_callers",
        "night_calls",
        "night_call_share",
        "mean_inter_call_sec",
        "unique_cells",
        "cell_switches",
        "data_volume",
    ]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    required = ["run_id", "caller_id", "callee_id", "timestamp"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for traffic/mobility features: {missing}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["timestamp"]).copy()
    if work.empty:
        return pd.DataFrame(columns=out_cols)

    work["caller_id"] = _clean_id(work["caller_id"])
    work["callee_id"] = _clean_id(work["callee_id"])
    work["is_call"] = work["CDR_type"].isin(CALL_TYPES) if "CDR_type" in work.columns else True

    if run_hours is not None:
        run_start = work.groupby("run_id")["timestamp"].transform("min")
        work = work[work["timestamp"] < run_start + pd.Timedelta(hours=run_hours)]

    cell_col = next(
        (c for c in ("cell_id", "lac_cell", "bts_id", "tower_id") if c in work.columns),
        None,
    )
    dur_col = next(
        (c for c in ("duration_seconds", "duration", "call_duration") if c in work.columns),
        None,
    )

    # The SIM's own tower: the caller's cell for its outgoing calls, the callee's cell for incoming ones.
    out_cells = work[cell_col] if cell_col else pd.Series("", index=work.index)
    in_cells = work[DST_CELL_COLUMN] if DST_CELL_COLUMN in work.columns else pd.Series("", index=work.index)
    out_side = work.assign(sim_id=work["caller_id"], direction="out", _cell=out_cells)
    in_side = work.assign(sim_id=work["callee_id"], direction="in", _cell=in_cells)
    links = pd.concat([out_side, in_side], ignore_index=True)
    links["_cell"] = links["_cell"].astype(str).str.strip()
    links.loc[links["_cell"].str.lower().isin(MISSING_CELLS), "_cell"] = ""

    if local_prefix:
        links = links[links["sim_id"].str.startswith(local_prefix)]

    if links.empty:
        return pd.DataFrame(columns=out_cols)

    # Window anchor matches sim_graph_features.py: first seen record per (run_id, sim_id)
    links["first_activity"] = links.groupby(KEYS)["timestamp"].transform("min")
    sims = links[KEYS].drop_duplicates().set_index(KEYS).sort_index()

    # Drop self-calls: compare the two ends of the call, not sim_id, which equals callee_id on incoming rows.
    calls = links[links["is_call"] & (links["caller_id"] != links["callee_id"])].copy()
    calls["_dur"] = (
        pd.to_numeric(calls[dur_col], errors="coerce").fillna(0.0) if dur_col else 0.0
    )
    calls["_is_night"] = (
        (calls["timestamp"].dt.hour >= night_hours[0])
        & (calls["timestamp"].dt.hour < night_hours[1])
    )

    # Internet use: the total size of the SIM's DATA records. A DATA record names the SIM on both
    # sides, so only its outgoing row is counted. The number of DATA records is left out on purpose:
    # every SIM-box card in two FraudZen families has exactly 20, a simulator rule, not behaviour.
    is_data = links["CDR_type"].eq("DATA") if "CDR_type" in links.columns else pd.Series(False, index=links.index)
    data = links[is_data & (links["direction"] == "out")].copy()
    data["_size"] = pd.to_numeric(data["size"], errors="coerce").fillna(0.0) if "size" in data.columns else 0.0

    tables: list[pd.DataFrame] = []
    for hours in windows:
        in_win = calls[
            calls["timestamp"] < calls["first_activity"] + pd.Timedelta(hours=hours)
        ].sort_values(KEYS + ["timestamp"], kind="mergesort")

        table = sims.copy()
        table["window_hours"] = int(hours)
        data_in_win = data[data["timestamp"] < data["first_activity"] + pd.Timedelta(hours=hours)]
        table["data_volume"] = (
            data_in_win.groupby(KEYS)["_size"].sum().reindex(table.index, fill_value=0.0).astype(float)
        )

        if in_win.empty:
            for col in (
                "call_count",
                "out_calls",
                "in_calls",
                "night_calls",
                "unique_callees",
                "unique_callers",
                "unique_cells",
                "cell_switches",
            ):
                table[col] = 0
            for col in ("total_duration_sec", "mean_duration_sec", "night_call_share"):
                table[col] = 0.0
            for col in ("out_in_ratio", "mean_inter_call_sec"):
                table[col] = np.nan
            tables.append(table.reset_index())
            continue

        grp = in_win.groupby(KEYS, sort=True)
        table["call_count"] = grp.size().reindex(table.index, fill_value=0).astype(int)
        table["out_calls"] = (
            in_win[in_win["direction"] == "out"]
            .groupby(KEYS)
            .size()
            .reindex(table.index, fill_value=0)
            .astype(int)
        )
        table["in_calls"] = (
            in_win[in_win["direction"] == "in"]
            .groupby(KEYS)
            .size()
            .reindex(table.index, fill_value=0)
            .astype(int)
        )
        # Share of the SIM's calls that it made: 1 = only outgoing, 0 = only incoming, empty = no calls.
        all_calls = table["out_calls"] + table["in_calls"]
        table["out_in_ratio"] = table["out_calls"] / all_calls.where(all_calls > 0)

        dur_sum = grp["_dur"].sum().reindex(table.index, fill_value=0.0)
        table["total_duration_sec"] = dur_sum
        table["mean_duration_sec"] = np.where(
            table["call_count"] > 0,
            dur_sum / table["call_count"].replace(0, np.nan),
            0.0,
        )

        table["unique_callees"] = (
            in_win[in_win["direction"] == "out"]
            .groupby(KEYS)["callee_id"]
            .nunique()
            .reindex(table.index, fill_value=0)
            .astype(int)
        )
        table["unique_callers"] = (
            in_win[in_win["direction"] == "in"]
            .groupby(KEYS)["caller_id"]
            .nunique()
            .reindex(table.index, fill_value=0)
            .astype(int)
        )

        night_cnt = grp["_is_night"].sum().reindex(table.index, fill_value=0).astype(int)
        table["night_calls"] = night_cnt
        table["night_call_share"] = np.where(
            table["call_count"] > 0,
            night_cnt / table["call_count"].replace(0, np.nan),
            0.0,
        )

        gaps = (
            in_win.groupby(KEYS)["timestamp"]
            .diff()
            .dt.total_seconds()
            .groupby([in_win["run_id"], in_win["sim_id"]])
            .mean()
            .reindex(table.index)
        )
        table["mean_inter_call_sec"] = gaps

        if cell_col is not None:
            valid_cells = in_win[in_win["_cell"] != ""]
            table["unique_cells"] = (
                valid_cells.groupby(KEYS)["_cell"]
                .nunique()
                .reindex(table.index, fill_value=0)
                .astype(int)
            )
            switches = (
                valid_cells.groupby(KEYS)["_cell"]
                .apply(lambda s: int((s != s.shift()).sum() - 1) if len(s) > 1 else 0)
                .reindex(table.index, fill_value=0)
                .astype(int)
            )
            table["cell_switches"] = switches
        else:
            table["unique_cells"] = 0
            table["cell_switches"] = 0

        tables.append(table.reset_index())

    return pd.concat(tables, ignore_index=True)[out_cols]


def build_for_all_runs(
    fraudzen_root: Path,
    config_path: str = "configs/config.yaml",
) -> pd.DataFrame:
    traces = sorted(Path(fraudzen_root).rglob("Op_1_CDRTrace.txt"))
    if not traces:
        raise FileNotFoundError(f"No FraudZen runs found under {fraudzen_root}")
    tables = []
    for number, trace in enumerate(traces, start=1):
        run_id = trace.parent.relative_to(fraudzen_root).as_posix()
        records = extract_fraudzen_scenario(trace.parent, config_path=config_path, run_id=run_id)
        tables.append(build_traffic_mobility_features(records, config_path=config_path, local_prefix=LOCAL_PREFIX))
        print(f"{number}/{len(traces)} {run_id}", flush=True)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build traffic and mobility features per SIM and window.")
    parser.add_argument("--fraudzen-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/traffic_mobility_features.parquet"))
    args = parser.parse_args()
    features = build_for_all_runs(args.fraudzen_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.output, index=False)
    print(f"Saved {len(features):,} rows to {args.output}")


if __name__ == "__main__":
    main()
