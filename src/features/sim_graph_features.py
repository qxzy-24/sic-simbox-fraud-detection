"""Call-graph features with one row per SIM and time window.

Each SIM's window starts at its first activity: the first record (call, SMS or data)
in which it appears. Only voice calls count as contacts. No fraud label is used.

Run on the full dataset:
    python -m src.features.sim_graph_features --fraudzen-root <path to FraudZen_Cdrs>
"""

import argparse
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from src.data.extract import extract_fraudzen_scenario

CALL_TYPES = {"MOC", "I-MOC", "MTC"}    # local to local, local to foreign, foreign to local
LOCAL_PREFIX = "244005"                 # numbers of our operator, without "+"
KEYS = ["run_id", "sim_id"]


def _clean_id(ids: pd.Series) -> pd.Series:
    return ids.astype(str).str.strip().str.lstrip("+")


def build_sim_graph_features(
    records: pd.DataFrame,
    windows_hours: Iterable[int] = (1, 6, 24),
    local_prefix: Optional[str] = None,
    run_hours: Optional[int] = 24,
) -> pd.DataFrame:
    """Return one row per (run_id, sim_id, window_hours).

    out_contacts    different numbers the SIM called
    in_contacts     different numbers that called the SIM
    contacts        different numbers in either direction
    callback_share  share of called numbers that also called the SIM, in any order
                    (NaN if the SIM called nobody)

    local_prefix keeps only SIMs whose number starts with it; other numbers still count as contacts.
    run_hours ignores records after the first hours of each run, so the one-week run matches the others.
    """
    required = ["run_id", "caller_id", "callee_id", "timestamp"]
    missing = [c for c in required if c not in records.columns]
    if missing:
        raise ValueError(f"Missing required columns for graph features: {missing}")

    work = records[required].copy()
    work["caller_id"] = _clean_id(work["caller_id"])
    work["callee_id"] = _clean_id(work["callee_id"])
    work["is_call"] = records["CDR_type"].isin(CALL_TYPES) if "CDR_type" in records.columns else True
    if run_hours is not None:
        run_start = work.groupby("run_id")["timestamp"].transform("min")
        work = work[work["timestamp"] < run_start + pd.Timedelta(hours=run_hours)]

    # See every record from both sides: once for the caller and once for the callee.
    out_side = work.rename(columns={"caller_id": "sim_id", "callee_id": "contact"}).assign(direction="out")
    in_side = work.rename(columns={"callee_id": "sim_id", "caller_id": "contact"}).assign(direction="in")
    links = pd.concat([out_side, in_side], ignore_index=True)
    if local_prefix:
        links = links[links["sim_id"].str.startswith(local_prefix)]

    links["first_activity"] = links.groupby(KEYS)["timestamp"].transform("min")
    sims = links[KEYS].drop_duplicates().set_index(KEYS).sort_index()
    calls = links[links["is_call"] & (links["sim_id"] != links["contact"])]

    tables = []
    for hours in windows_hours:
        in_window = calls[calls["timestamp"] < calls["first_activity"] + pd.Timedelta(hours=hours)]
        pairs = in_window[KEYS + ["contact", "direction"]].drop_duplicates()
        called = pairs[pairs["direction"] == "out"]
        callers = pairs[pairs["direction"] == "in"]
        both = called.merge(callers, on=KEYS + ["contact"])

        table = sims.copy()                 # active SIMs without calls stay in the table with 0 contacts
        table["window_hours"] = hours
        table["out_contacts"] = called.groupby(KEYS).size()
        table["in_contacts"] = callers.groupby(KEYS).size()
        table["contacts"] = pairs.drop_duplicates(KEYS + ["contact"]).groupby(KEYS).size()
        counts = ["out_contacts", "in_contacts", "contacts"]
        table[counts] = table[counts].fillna(0).astype(int)
        n_both = both.groupby(KEYS).size().reindex(table.index, fill_value=0)
        table["callback_share"] = n_both / table["out_contacts"].where(table["out_contacts"] > 0)
        tables.append(table.reset_index())
    return pd.concat(tables, ignore_index=True)


def build_for_all_runs(fraudzen_root: Path, config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Build the features run by run, so only one run is in memory at a time."""
    traces = sorted(Path(fraudzen_root).rglob("Op_1_CDRTrace.txt"))
    if not traces:
        raise FileNotFoundError(f"No FraudZen runs found under {fraudzen_root}")
    tables = []
    for number, trace in enumerate(traces, start=1):
        run_id = trace.parent.relative_to(fraudzen_root).as_posix()
        records = extract_fraudzen_scenario(trace.parent, config_path=config_path, run_id=run_id)
        tables.append(build_sim_graph_features(records, local_prefix=LOCAL_PREFIX))
        print(f"{number}/{len(traces)} {run_id}", flush=True)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build call-graph features for all FraudZen runs.")
    parser.add_argument("--fraudzen-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/sim_graph_features.parquet"))
    args = parser.parse_args()
    features = build_for_all_runs(args.fraudzen_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.output, index=False)
    print(f"Saved {len(features):,} rows to {args.output}")


if __name__ == "__main__":
    main()
