import pandas as pd

from src.features.sim_graph_features import build_sim_graph_features
from src.features.traffic_mobility import build_traffic_mobility_features

START = pd.Timestamp("2026-01-01T00:00:00Z")


def _records(rows):
    """rows: (hours after START, type, caller, callee, caller cell, callee cell)"""
    df = pd.DataFrame(rows, columns=["hour", "CDR_type", "caller_id", "callee_id", "cell_id", "current_dst_cellId"])
    df["timestamp"] = START + pd.to_timedelta(df.pop("hour"), unit="h")
    return df.assign(run_id="run-1", duration_seconds=60)


def _row(features, sim, hours=24):
    match = (features["sim_id"] == sim) & (features["window_hours"] == hours)
    assert match.sum() == 1
    return features[match].iloc[0]


def test_incoming_calls_are_counted_and_self_calls_are_not():
    records = _records([
        (0, "MOC", "a", "b", "1", "2"),
        (1, "MOC", "b", "a", "2", "3"),
        (2, "MOC", "c", "a", "4", "3"),
        (3, "MOC", "a", "a", "1", "1"),     # self-call
    ])
    row = _row(build_traffic_mobility_features(records, windows_hours=[24]), "a")
    assert (row["out_calls"], row["in_calls"], row["call_count"]) == (1, 2, 3)
    assert (row["unique_callees"], row["unique_callers"]) == (1, 2)


def test_out_in_ratio_is_the_share_of_outgoing_calls():
    records = _records([
        (0, "MOC", "a", "b", "1", "2"),
        (1, "MOC", "a", "c", "1", "3"),
        (2, "MOC", "a", "d", "1", "4"),
        (3, "MOC", "b", "a", "2", "1"),
        (4, "DATA", "e", "e", "5", "5"),    # e has no calls
    ])
    features = build_traffic_mobility_features(records, windows_hours=[24])
    assert _row(features, "a")["out_in_ratio"] == 0.75    # 3 out, 1 in
    assert _row(features, "c")["out_in_ratio"] == 0.0     # only received a call
    assert pd.isna(_row(features, "e")["out_in_ratio"])


def test_towers_are_the_sims_own_and_unknown_is_skipped():
    records = _records([
        (0, "MOC", "a", "b", "1", "2"),     # a is at tower 1
        (1, "MOC", "b", "a", "2", "3"),     # a is at tower 3, b's tower 2 is not a's
        (2, "MTC", "x", "a", "0", "3"),     # foreign caller, tower 0 means unknown
    ])
    features = build_traffic_mobility_features(records, windows_hours=[24])
    assert _row(features, "a")["unique_cells"] == 2
    assert _row(features, "x")["unique_cells"] == 0


def test_contact_counts_match_the_graph_features():
    sample = pd.read_csv("data/sample/calls.csv", parse_dates=["timestamp"])
    traffic = build_traffic_mobility_features(sample)
    graph = build_sim_graph_features(sample)
    both = traffic.merge(graph, on=["run_id", "sim_id", "window_hours"], validate="one_to_one")
    assert len(both) == len(graph)
    assert (both["unique_callees"] == both["out_contacts"]).all()
    assert (both["unique_callers"] == both["in_contacts"]).all()


def test_data_volume_is_the_sims_own_internet_use_in_its_window():
    records = _records([
        (0, "DATA", "a", "a", "1", "1"),
        (0.5, "DATA", "a", "a", "1", "1"),
        (0.7, "DATA", "b", "b", "2", "2"),
        (0.8, "MO-SMS", "a", "b", "1", "2"),
        (2, "DATA", "a", "a", "1", "1"),      # after a's 1-hour window
    ]).assign(size=[100, 50, 7, 999, 25])
    features = build_traffic_mobility_features(records, windows_hours=[1, 24])
    assert _row(features, "a", 1)["data_volume"] == 150       # counted once, SMS left out
    assert _row(features, "a", 24)["data_volume"] == 175
    assert _row(features, "b", 24)["data_volume"] == 7
    assert "data_records" not in features.columns             # the record count is a simulator rule


def test_data_volume_is_zero_without_size_information():
    features = build_traffic_mobility_features(_records([(0, "MOC", "a", "b", "1", "2")]), windows_hours=[24])
    assert (features["data_volume"] == 0).all()
