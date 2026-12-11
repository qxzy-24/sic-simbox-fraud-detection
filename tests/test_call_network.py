import json

import pandas as pd
import pytest

from src.features.call_network import build_call_network
from src.features.sim_graph_features import build_sim_graph_features

START = pd.Timestamp("2026-01-01T00:00:00Z")


def _records(rows):
    """rows: (hours after START, type, caller, callee, seconds)"""
    df = pd.DataFrame(rows, columns=["hour", "CDR_type", "caller_id", "callee_id", "duration_seconds"])
    df["timestamp"] = START + pd.to_timedelta(df.pop("hour"), unit="h")
    return df.assign(run_id="run-1")


def _edges(network):
    return {(e["source"], e["target"]): (e["calls"], e["total_seconds"]) for e in network["edges"]}


def test_keeps_only_the_sim_its_contacts_and_their_calls():
    records = _records([
        (0, "MOC", "a", "b", 10),
        (1, "MOC", "a", "b", 20),
        (2, "MOC", "a", "c", 5),
        (3, "MOC", "b", "a", 7),
        (4, "MOC", "d", "a", 8),
        (5, "MOC", "b", "c", 9),        # between two contacts: kept
        (6, "MOC", "e", "f", 9),        # nothing to do with a: left out
        (7, "MO-SMS", "a", "g", 0),     # not a call: left out
        (8, "DATA", "a", "a", 0),
    ])
    network = build_call_network(records, "a")
    assert {n["id"]: n["role"] for n in network["nodes"]} == {
        "a": "flagged", "b": "both", "c": "called", "d": "caller",
    }
    assert _edges(network) == {
        ("a", "b"): (2, 30), ("a", "c"): (1, 5), ("b", "a"): (1, 7), ("d", "a"): (1, 8), ("b", "c"): (1, 9),
    }
    assert json.loads(json.dumps(network)) == network


def test_window_starts_at_first_activity_and_excludes_its_end():
    records = _records([
        (0, "MOC", "b", "c", 1),        # before a's window
        (10, "DATA", "a", "a", 0),      # first activity of a
        (10.5, "MOC", "a", "b", 1),
        (10.6, "MOC", "a", "c", 1),
        (11, "MOC", "a", "d", 1),       # exactly at the end of the 1-hour window
    ])
    assert set(_edges(build_call_network(records, "a", window_hours=1))) == {("a", "b"), ("a", "c")}


def test_shows_the_contacts_with_the_most_calls_but_counts_all():
    records = _records([(0, "MOC", "a", "b", 1), (1, "MOC", "a", "c", 1), (2, "MOC", "c", "a", 1), (3, "MOC", "a", "d", 1)])
    network = build_call_network(records, "a", max_contacts=2)
    assert [n["id"] for n in network["nodes"]] == ["a", "c", "b"]
    assert (network["contacts"], network["contacts_shown"]) == (3, 2)
    assert network["callback_share"] == pytest.approx(1 / 3)


def test_sim_without_calls_is_shown_alone():
    network = build_call_network(_records([(0, "DATA", "a", "a", 0)]), "a")
    assert [n["id"] for n in network["nodes"]] == ["a"]
    assert network["edges"] == []
    assert network["callback_share"] is None


def test_unknown_sim_and_mixed_runs_give_clear_errors():
    records = _records([(0, "MOC", "a", "b", 1)])
    with pytest.raises(ValueError, match="no records"):
        build_call_network(records, "z")
    with pytest.raises(ValueError, match="one run"):
        build_call_network(pd.concat([records, records.assign(run_id="run-2")]), "a")


def test_counts_match_the_features():
    sample = pd.read_csv("data/sample/calls.csv", parse_dates=["timestamp"])
    sample = sample[sample["run_id"] == sample["run_id"].iloc[0]]
    for row in build_sim_graph_features(sample).itertuples():
        network = build_call_network(sample, row.sim_id, window_hours=row.window_hours)
        assert [network[c] for c in ("out_contacts", "in_contacts", "contacts")] == [
            row.out_contacts, row.in_contacts, row.contacts,
        ]
        assert network["callback_share"] == (None if pd.isna(row.callback_share) else pytest.approx(row.callback_share))


def test_network_drawing_shows_every_sim_with_its_role():
    from src.features.call_network import ROLE_STYLE, network_to_dot

    records = _records([
        (0, "MOC", "24400500001", "24400500002", 10),
        (1, "MOC", "24400500002", "24400500001", 10),
        (2, "MOC", "24400500001", "24400500003", 10),
        (3, "MOC", "24400500004", "24400500001", 10),
        (4, "MOC", "24400500002", "24400500003", 10),
    ])
    dot = network_to_dot(build_call_network(records, "24400500001"))
    assert dot.startswith("digraph {") and dot.endswith("}")
    for number, role in [("24400500001", "flagged"), ("24400500002", "both"), ("24400500003", "called"), ("24400500004", "caller")]:
        line = next(l for l in dot.splitlines() if l.strip().startswith(f'"{number}" ['))
        assert ROLE_STYLE[role]["fillcolor"] in line and f'label="{number[-4:]}"' in line
    assert '"24400500001" -> "24400500003" [label="1"' in dot
    assert '"24400500002" -> "24400500003" [color="#c9c9c9"' in dot      # between two contacts: no label


def test_network_drawing_removes_quotes_from_ids():
    from src.features.call_network import network_to_dot

    network = {"sim_id": 'a"b', "nodes": [{"id": 'a"b', "role": "flagged"}], "edges": []}
    assert '"ab" [label="ab"' in network_to_dot(network)


def test_call_duration_is_optional():
    records = _records([(0, "MOC", "a", "b", 10)]).drop(columns="duration_seconds")
    assert build_call_network(records, "a")["edges"][0]["total_seconds"] == 0
