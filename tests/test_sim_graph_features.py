import networkx as nx
import pandas as pd
import pytest

from src.features.sim_graph_features import build_sim_graph_features

START = pd.Timestamp("2026-01-01T00:00:00Z")


def _records(rows):
    """rows: (hours after START, type, caller, callee)"""
    df = pd.DataFrame(rows, columns=["hour", "CDR_type", "caller_id", "callee_id"])
    df["timestamp"] = START + pd.to_timedelta(df.pop("hour"), unit="h")
    return df.assign(run_id="run-1")


def _row(features, sim, hours, run="run-1"):
    match = (features["run_id"] == run) & (features["sim_id"] == sim) & (features["window_hours"] == hours)
    assert match.sum() == 1
    return features[match].iloc[0]


def test_matches_networkx_on_sample():
    sample = pd.read_csv("data/sample/calls.csv", parse_dates=["timestamp"])
    features = build_sim_graph_features(sample, windows_hours=[24])
    graph = nx.DiGraph(list(zip(sample["caller_id"], sample["callee_id"])))
    assert len(features) == graph.number_of_nodes()
    for sim in graph:
        called, callers = set(graph.successors(sim)), set(graph.predecessors(sim))
        row = _row(features, sim, 24, run="sample-run-1")
        assert row["out_contacts"] == len(called)
        assert row["in_contacts"] == len(callers)
        assert row["contacts"] == len(called | callers)
        assert row["callback_share"] == pytest.approx(len(called & callers) / len(called))


def test_window_starts_at_first_activity_and_excludes_its_end():
    records = _records([
        (0, "MOC", "other", "someone"),
        (10, "DATA", "a", "a"),         # first activity of a, so its 1-hour window is 10:00 to 11:00
        (10.5, "MOC", "a", "b"),
        (11, "MOC", "a", "c"),          # exactly at the end of the 1-hour window
        (15, "MOC", "a", "d"),
    ])
    features = build_sim_graph_features(records)
    assert [_row(features, "a", h)["out_contacts"] for h in (1, 6, 24)] == [1, 3, 3]


def test_only_calls_count_and_silent_sims_are_kept():
    records = _records([
        (0, "DATA", "a", "a"),
        (1, "MO-SMS", "a", "b"),
        (2, "MOC", "a", "a"),
    ])
    row = _row(build_sim_graph_features(records), "a", 24)
    assert row["contacts"] == 0
    assert pd.isna(row["callback_share"])


def test_foreign_numbers_are_contacts_but_get_no_row():
    records = _records([(0, "MTC", "+3312345", "+2440051"), (1, "I-MOC", "+2440051", "+3312345")])
    features = build_sim_graph_features(records, local_prefix="244005")
    assert set(features["sim_id"]) == {"2440051"}
    assert _row(features, "2440051", 24)["callback_share"] == 1.0


def test_runs_are_not_mixed_and_labels_are_not_used():
    one = _records([(0, "MOC", "a", "b"), (1, "MOC", "a", "c")])
    two = _records([(0, "MOC", "b", "a")]).assign(run_id="run-2")
    both = pd.concat([one, two], ignore_index=True)
    features = build_sim_graph_features(both)
    assert _row(features, "a", 24)["callback_share"] == 0
    assert _row(features, "a", 24, run="run-2")["in_contacts"] == 1
    for label in (0, 1):
        pd.testing.assert_frame_equal(features, build_sim_graph_features(both.assign(is_fraud=label)))


def test_records_after_the_first_day_are_ignored():
    records = _records([(0, "MOC", "x", "y"), (20, "MOC", "a", "b"), (25, "MOC", "a", "c")])
    assert _row(build_sim_graph_features(records), "a", 24)["out_contacts"] == 1
