"""Build the train, validation and test feature files that the models read.

For every FraudZen run: traffic, mobility and call-graph features per SIM and window
(build_features.py), the fraud label of each SIM, and the run's split (split.py).
Labels are added after the features, so no feature can use them.

FraudZen repeats the same normal subscribers in almost every run, so each phone number also
gets one split. Train leaves out the normal SIMs of validation and test numbers, and
seen_in_train marks the validation and test SIMs whose number is also in train (split.py).

Build all three files (about 20 minutes for the 54 runs):
    python -m src.features.build_dataset --fraudzen-root <path to FraudZen_Cdrs>
"""

import argparse
from pathlib import Path
from typing import Union

import pandas as pd

from src.data.extract import extract_fraudzen_scenario, load_config, load_fraud_users
from src.data.split import assign_number_splits, assign_run_splits, keep_normal_numbers_apart
from src.features.build_features import add_window_metadata, build_features
from src.features.sim_graph_features import LOCAL_PREFIX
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


def _split_settings(config_path: Union[str, Path]) -> dict:
    cfg = load_config(config_path)
    split_cfg = cfg.get("split", {})
    return {
        "train_fraction": float(split_cfg.get("train_fraction", 0.70)),
        "validation_fraction": float(split_cfg.get("validation_fraction", 0.15)),
        "test_fraction": float(split_cfg.get("test_fraction", 0.15)),
        "random_seed": int(cfg.get("random_seed", 42)),
    }


def split_runs(run_ids: list[str], config_path: Union[str, Path] = "configs/config.yaml") -> dict[str, str]:
    """Assign each whole run to train, validation or test, with the fractions and seed in the config."""
    return assign_run_splits(run_ids, **_split_settings(config_path))


def build_run(run_dir: Path, run_id: str, config_path: Union[str, Path] = "configs/config.yaml") -> pd.DataFrame:
    """Return the features of one run, with is_fraud = 1 for the SIMs in its fraudulentUsers.txt."""
    records = extract_fraudzen_scenario(run_dir, config_path=config_path, run_id=run_id)
    features = build_features(records, config_path=config_path, local_prefix=LOCAL_PREFIX)
    features = add_window_metadata(features, records, run_hours=24, local_prefix=LOCAL_PREFIX)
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
    number_split = assign_number_splits(features["sim_id"].unique(), **_split_settings(config_path))
    features = keep_normal_numbers_apart(features, number_split)

    saved = {}
    for split in SPLITS:
        part = features[features["split"] == split].reset_index(drop=True)
        saved[split] = save_dataframe(part, Path(output_dir) / f"{split}_features.parquet")
    summary = features.groupby(["split", "window_hours"])["is_fraud"].agg(sims="size", fraud="sum")
    summary["runs"] = features.groupby(["split", "window_hours"])["run_id"].nunique()
    summary["new_sims"] = (~features["seen_in_train"]).groupby([features["split"], features["window_hours"]]).sum()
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
