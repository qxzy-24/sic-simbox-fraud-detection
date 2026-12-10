"""Build the train, validation and test feature files that the models read.

For every FraudZen run: traffic, mobility and call-graph features per SIM and window
(build_features.py), the fraud label of each SIM, and the run's split (split.py).
Labels are added after the features, so no feature can use them.

Build all three files (about 20 minutes for the 54 runs):
    python -m src.features.build_dataset --fraudzen-root <path to FraudZen_Cdrs>
"""

import argparse
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.data.extract import extract_fraudzen_scenario, load_config, load_fraud_users
from src.data.split import assign_run_splits, cap_run_duration_hours
from src.features.build_features import build_features
from src.features.sim_graph_features import LOCAL_PREFIX
from src.features.traffic_mobility import _clean_id
from src.utils.io import save_dataframe

SPLITS = ("train", "validation", "test")
TRACE_FILE = "Op_1_CDRTrace.txt"


def find_runs(fraudzen_root: Union[str, Path]) -> dict[str, Path]:
    """Return each run's id (its folder path under the root, such as all_naive/all_naive_3%_5sims) and folder."""
    root = Path(fraudzen_root)
    runs = {trace.parent.relative_to(root).as_posix(): trace.parent for trace in sorted(root.rglob(TRACE_FILE))}
    if not runs:
        raise FileNotFoundError(f"No FraudZen runs found under {root}")
    return runs


def split_runs(run_ids: list[str], config_path: Union[str, Path] = "configs/config.yaml") -> dict[str, str]:
    """Assign each whole run to train, validation or test, with the fractions and seed in the config."""
    cfg = load_config(config_path)
    split_cfg = cfg.get("split", {})
    return assign_run_splits(
        run_ids,
        train_fraction=float(split_cfg.get("train_fraction", 0.70)),
        validation_fraction=float(split_cfg.get("validation_fraction", 0.15)),
        test_fraction=float(split_cfg.get("test_fraction", 0.15)),
        random_seed=int(cfg.get("random_seed", 42)),
    )


def _attach_window_metadata(
    features: pd.DataFrame,
    records: pd.DataFrame,
    run_hours: Optional[int] = 24,
    local_prefix: Optional[str] = LOCAL_PREFIX,
) -> pd.DataFrame:
    """Attach first_activity, run_end, observed_hours, and is_window_complete without dropping rows."""
    if features.empty:
        return features.assign(
            first_activity=pd.Series(dtype="datetime64[ns, UTC]"),
            run_end=pd.Series(dtype="datetime64[ns, UTC]"),
            observed_hours=pd.Series(dtype="float64"),
            is_window_complete=pd.Series(dtype="bool"),
        )

    work = records.copy()
    if "timestamp" in work.columns:
        work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    if run_hours is not None and run_hours > 0 and "run_id" in work.columns and "timestamp" in work.columns:
        work = cap_run_duration_hours(work, max_hours=float(run_hours))

    role_frames: list[pd.DataFrame] = []
    for col_name in ("caller_id", "callee_id", "sim_id"):
        if col_name in work.columns:
            role_frames.append(
                pd.DataFrame(
                    {
                        "run_id": work["run_id"].astype(str).str.strip(),
                        "sim_id": _clean_id(work[col_name]),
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
        .assign(run_id=lambda d: d["run_id"].astype(str).str.strip())
        .groupby("run_id", as_index=False)["timestamp"]
        .max()
        .rename(columns={"timestamp": "run_end"})
    )

    out = features.merge(sim_anchors, on=["run_id", "sim_id"], how="left")
    out = out.merge(run_ends, on="run_id", how="left")

    avail_hours = ((out["run_end"] - out["first_activity"]).dt.total_seconds() / 3600.0).clip(lower=0.0)
    win_hours_num = out["window_hours"].astype(float)
    out["observed_hours"] = avail_hours.where(avail_hours < win_hours_num, win_hours_num)
    out["is_window_complete"] = (out["run_end"] - out["first_activity"]) >= pd.to_timedelta(
        win_hours_num, unit="h"
    )
    return out


def build_run(run_dir: Path, run_id: str, config_path: Union[str, Path] = "configs/config.yaml") -> pd.DataFrame:
    """Return the features of one run, with is_fraud = 1 for the SIMs in its fraudulentUsers.txt."""
    records = extract_fraudzen_scenario(run_dir, config_path=config_path, run_id=run_id)
    features = build_features(records, config_path=config_path, local_prefix=LOCAL_PREFIX)
    features = _attach_window_metadata(features, records, run_hours=24, local_prefix=LOCAL_PREFIX)
    fraud = load_fraud_users(run_dir / "fraudulentUsers.txt")
    return features.assign(is_fraud=features["sim_id"].isin(fraud).astype(int))


def build_dataset(
    fraudzen_root: Union[str, Path],
    output_dir: Union[str, Path] = "data/processed",
    config_path: Union[str, Path] = "configs/config.yaml",
) -> dict[str, Path]:
    """Build the features of every run and save one file per split. Returns the saved paths."""
    runs = find_runs(fraudzen_root)
    run_split = split_runs(list(runs), config_path=config_path)
    tables = []
    for number, (run_id, run_dir) in enumerate(runs.items(), start=1):
        tables.append(build_run(run_dir, run_id, config_path=config_path).assign(split=run_split[run_id]))
        print(f"{number}/{len(runs)} {run_split[run_id]:<10} {run_id}", flush=True)
    features = pd.concat(tables, ignore_index=True)

    saved = {}
    for split in SPLITS:
        part = features[features["split"] == split].reset_index(drop=True)
        saved[split] = save_dataframe(part, Path(output_dir) / f"{split}_features.parquet")
    summary = features.groupby(["split", "window_hours"])["is_fraud"].agg(sims="size", fraud="sum")
    summary["runs"] = features.groupby(["split", "window_hours"])["run_id"].nunique()
    print(summary.reindex(SPLITS, level="split"))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train, validation and test feature files from FraudZen.")
    parser.add_argument("--fraudzen-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    for split, path in build_dataset(args.fraudzen_root, args.output_dir, args.config).items():
        print(f"Saved {split} to {path}")


if __name__ == "__main__":
    main()
