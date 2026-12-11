from pathlib import Path

import pandas as pd

from src.data.split import assign_run_splits, split_by_run
from src.utils.replay import replay_csv


def _make_synthetic_runs(n_runs: int = 10, rows_per_run: int = 20) -> pd.DataFrame:
    records = []
    for r in range(n_runs):
        run_id = f"scenario_a/run_{r:02d}"
        for i in range(rows_per_run):
            records.append(
                {
                    "run_id": run_id,
                    "sim_id": f"sim_{(i % 4) + 1}",
                    "caller_id": f"sim_{(i % 4) + 1}",
                    "callee_id": f"sim_{((i + 1) % 4) + 1}",
                    "timestamp": pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(minutes=i * 5),
                    "duration_seconds": 30 + i,
                    "cell_id": f"tower_{(i % 3) + 1}",
                    "is_fraud": int(r % 3 == 0 and i % 4 == 0),
                }
            )
    return pd.DataFrame(records)


def test_no_run_id_overlap_across_splits():
    df = _make_synthetic_runs(n_runs=10, rows_per_run=10)
    out = split_by_run(df, config_path="configs/config.yaml")

    assert "split" in out.columns
    assert set(out["split"].dropna().unique()).issubset({"train", "validation", "test"})

    train_runs = set(out.loc[out["split"] == "train", "run_id"])
    val_runs = set(out.loc[out["split"] == "validation", "run_id"])
    test_runs = set(out.loc[out["split"] == "test", "run_id"])

    assert train_runs.isdisjoint(val_runs)
    assert train_runs.isdisjoint(test_runs)
    assert val_runs.isdisjoint(test_runs)
    assert train_runs | val_runs | test_runs == set(df["run_id"].unique())


def test_split_is_deterministic_for_same_seed():
    df = _make_synthetic_runs(n_runs=10, rows_per_run=5)
    split_a = split_by_run(df, config_path="configs/config.yaml")
    split_b = split_by_run(df, config_path="configs/config.yaml")

    pd.testing.assert_frame_equal(
        split_a[["run_id", "split"]].drop_duplicates().sort_values("run_id").reset_index(drop=True),
        split_b[["run_id", "split"]].drop_duplicates().sort_values("run_id").reset_index(drop=True),
    )


def test_sample_replay_order_and_labels():
    calls_path = Path("data/sample/calls.csv")
    labels_path = Path("data/sample/sim_labels.csv")
    assert calls_path.exists()
    assert labels_path.exists()

    events = list(replay_csv(calls_path, labels_path=labels_path))
    assert len(events) == 8

    timestamps = [pd.Timestamp(ev["timestamp"]) for ev in events]
    assert timestamps == sorted(timestamps)

    first_event = events[0]
    assert first_event["caller_id"] == "sim-a"
    assert first_event["is_fraud"] == 1



def test_variant_runs_stay_in_same_split():
    variant_runs = [
        "advanced_3%_50sims",
        "advanced_3%_50sims_3",
        "advanced_3%_50sims_4",
        "advanced_3%_50sims_5",
        "normal_1%_50sims",
        "normal_2%_50sims",
        "simbox_1%_50sims",
        "simbox_2%_50sims",
        "advanced_traffic_burst",
        "advanced_traffic_steady",
        "advanced_traffic_peak",
        "advanced_social_ring",
        "advanced_social_mesh",
        "advanced_social_hub",
    ]
    df = pd.DataFrame({"run_id": variant_runs, "val": range(len(variant_runs))})
    out = split_by_run(df, config_path="configs/config.yaml")

    variant_splits = out.loc[out["run_id"].isin(variant_runs[:4]), "split"].unique()
    assert len(variant_splits) == 1

    for family_prefix in ("advanced_traffic", "advanced_social"):
        fam_splits = set(out.loc[out["run_id"].str.startswith(family_prefix), "split"].dropna())
        assert len(fam_splits) >= 2


def _fraudzen_like_runs():
    """54 run names shaped like FraudZen: four families of 10 runs and one of 14 with a variant group."""
    runs = [f"{fam}/{fam}_{pct}%_{n}sims" for fam in ("advanced_mobility", "advanced_social", "advanced_traffic", "all_naive")
            for pct in (3, 12) for n in (5, 50, 100, 150, 200)]
    advanced = [f"all_advanced/advanced_{pct}%_{n}sims" for pct in (3, 12) for n in (5, 50, 100, 150, 200)]
    advanced += ["all_advanced/advanced_3%_50sims_3", "all_advanced/advanced_3%_50sims_4",
                 "all_advanced/advanced_3%_50sims_5", "all_advanced/advanced_3%_100sims_1week"]
    return runs + advanced


def test_every_family_gets_its_share_of_validation_and_test():
    runs = _fraudzen_like_runs()
    for seed in range(20):
        split = assign_run_splits(runs, random_seed=seed)
        counts = pd.Series(split).value_counts().to_dict()
        assert counts == {"train": 38, "validation": 8, "test": 8}
        families = pd.DataFrame({"family": [r.split("/")[0] for r in split], "split": list(split.values())})
        table = pd.crosstab(families["family"], families["split"])
        assert table["validation"].between(1, 2).all() and table["test"].between(1, 2).all()
        variants = {split[r] for r in runs if r.startswith("all_advanced/advanced_3%_50sims")}
        assert len(variants) == 1
