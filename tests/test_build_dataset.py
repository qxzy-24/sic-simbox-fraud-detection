import pandas as pd

from src.features.build_dataset import build_dataset, build_run, find_runs

HEADER = (
    "timestamp CDR_type src_number src_imei initial_src_cellId current_src_cellId "
    "dst_number dst_imei initial_dst_cellId current_dst_cellId duration size"
)
CARD, ALICE, BOB = "+24400500001", "+24400500002", "+24400500003"


def _line(clock, kind, caller, callee, caller_cell, callee_cell):
    return f"17-3-2021 {clock} {kind} {caller} 111 {caller_cell} {caller_cell} {callee} 222 {callee_cell} {callee_cell} 60 0"


def _make_run(folder, fraud_numbers=(CARD,)):
    folder.mkdir(parents=True)
    lines = [
        HEADER,
        _line("0:0:0", "DATA", CARD, CARD, 1, 1),
        _line("0:10:0", "MOC", CARD, ALICE, 1, 2),
        _line("0:20:0", "MOC", CARD, BOB, 1, 3),
        _line("2:0:0", "MOC", ALICE, BOB, 2, 3),
        _line("3:0:0", "MOC", BOB, ALICE, 3, 2),
        _line("4:0:0", "MO-SMS", ALICE, CARD, 2, 1),
    ]
    (folder / "Op_1_CDRTrace.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "fraudulentUsers.txt").write_text("\n".join(fraud_numbers) + "\n", encoding="utf-8")


def _make_root(tmp_path):
    root = tmp_path / "FraudZen_Cdrs"
    for name in ("fam_run_a", "fam_run_b", "fam_run_c"):
        _make_run(root / "fam" / name)
    return root


def test_each_run_goes_to_exactly_one_file(tmp_path):
    root = _make_root(tmp_path)
    saved = build_dataset(root, output_dir=tmp_path / "out")
    parts = {split: pd.read_parquet(path) for split, path in saved.items()}

    runs_per_split = {split: set(part["run_id"]) for split, part in parts.items()}
    assert sorted(run for runs in runs_per_split.values() for run in runs) == sorted(find_runs(root))
    for split, part in parts.items():
        assert (part["split"] == split).all()
        assert not part.duplicated(["run_id", "sim_id", "window_hours"]).any()


def test_labels_and_features(tmp_path):
    root = _make_root(tmp_path)
    run_dir = root / "fam" / "fam_run_a"
    features = build_run(run_dir, "fam/fam_run_a")
    day = features[features["window_hours"] == 24].set_index("sim_id")

    assert day["is_fraud"].to_dict() == {"24400500001": 1, "24400500002": 0, "24400500003": 0}
    assert day.loc["24400500001", ["out_calls", "in_calls", "out_contacts"]].tolist() == [2, 0, 2]
    assert day.loc["24400500002", ["out_calls", "in_calls", "callback_share"]].tolist() == [1, 2, 1.0]


def test_labels_do_not_change_the_features(tmp_path):
    root = _make_root(tmp_path)
    run_dir = root / "fam" / "fam_run_a"
    with_label = build_run(run_dir, "fam/fam_run_a").drop(columns="is_fraud")
    (run_dir / "fraudulentUsers.txt").write_text("", encoding="utf-8")
    without_label = build_run(run_dir, "fam/fam_run_a").drop(columns="is_fraud")
    pd.testing.assert_frame_equal(with_label, without_label)


def test_window_metadata_columns_and_completeness(tmp_path):
    run_dir = tmp_path / "FraudZen_Cdrs" / "fam" / "fam_late_sim"
    run_dir.mkdir(parents=True)
    lines = [
        HEADER,
        _line("0:0:0", "DATA", CARD, CARD, 1, 1),
        _line("1:0:0", "MOC", CARD, ALICE, 1, 2),
        _line("20:0:0", "MOC", BOB, ALICE, 3, 2),
        _line("23:59:0", "MO-SMS", ALICE, CARD, 2, 1),
    ]
    (run_dir / "Op_1_CDRTrace.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "fraudulentUsers.txt").write_text(f"{CARD}\n", encoding="utf-8")

    features = build_run(run_dir, "fam/fam_late_sim")
    for col in ("first_activity", "run_end", "observed_hours", "is_window_complete"):
        assert col in features.columns

    day = features[features["window_hours"] == 24].set_index("sim_id")
    expected_card_hours = round(23 + 59 / 60, 6)
    assert abs(float(day.loc["24400500001", "observed_hours"]) - expected_card_hours) < 1e-4
    assert bool(day.loc["24400500001", "is_window_complete"]) is False

    expected_bob_hours = round((23 + 59 / 60) - 20.0, 6)
    assert abs(float(day.loc["24400500003", "observed_hours"]) - expected_bob_hours) < 1e-4
    assert bool(day.loc["24400500003", "is_window_complete"]) is False
