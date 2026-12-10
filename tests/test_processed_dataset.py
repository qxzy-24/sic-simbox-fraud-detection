import pandas as pd

from src.features.build_features import build_processed_dataset


def test_processed_dataset_columns_and_truncation():
    rows = []
    for run_idx in range(1, 6):
        run_id = f"run_{run_idx}"
        t0 = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
        # SIM A starts at t0 (full 24h available)
        rows.append(
            {
                "run_id": run_id,
                "caller_id": "2440051001",
                "callee_id": "2440052001",
                "timestamp": t0 + pd.Timedelta(minutes=10),
                "duration_seconds": 30,
                "cell_id": "cell_1",
                "record_type": "MOC",
                "is_fraud": 1 if run_idx == 1 else 0,
            }
        )
        # SIM B starts 10 hours into the run (only 14h observable before t0 + 24h)
        rows.append(
            {
                "run_id": run_id,
                "caller_id": "2440051002",
                "callee_id": "2440052002",
                "timestamp": t0 + pd.Timedelta(hours=10),
                "duration_seconds": 45,
                "cell_id": "cell_2",
                "record_type": "MOC",
                "is_fraud": 0,
            }
        )
        # Anchor run_end at +24h via another record
        rows.append(
            {
                "run_id": run_id,
                "caller_id": "2440051001",
                "callee_id": "2440052001",
                "timestamp": t0 + pd.Timedelta(hours=24),
                "duration_seconds": 20,
                "cell_id": "cell_1",
                "record_type": "MOC",
                "is_fraud": 1 if run_idx == 1 else 0,
            }
        )

    df = pd.DataFrame(rows)
    ds = build_processed_dataset(df, windows_hours=[1, 6, 24], run_hours=24)

    for col in [
        "run_id",
        "sim_id",
        "window_hours",
        "fraud_label",
        "split",
        "first_activity",
        "run_end",
        "observed_hours",
        "is_window_complete",
    ]:
        assert col in ds.columns

    # No duplicate keys
    assert not ds.duplicated(subset=["run_id", "sim_id", "window_hours"]).any()

    # Check late-starting SIM B in run_1 at 24h window: truncated to 14h
    sim_b_24 = ds[
        (ds["run_id"] == "run_1")
        & (ds["sim_id"] == "2440051002")
        & (ds["window_hours"] == 24)
    ].iloc[0]
    assert abs(sim_b_24["observed_hours"] - 14.0) < 1e-6
    assert bool(sim_b_24["is_window_complete"]) is False

    # Same run_id never crosses splits
    run_splits = ds.groupby("run_id")["split"].nunique()
    assert (run_splits == 1).all()
