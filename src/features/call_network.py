"""Small call network around one flagged SIM, as JSON-ready data for the dashboard.

Uses the same rules as sim_graph_features.py: the window starts at the SIM's first activity,
and only voice calls count. No fraud label is used.

Save the networks of some SIMs from one run:
    python -m src.features.call_network --run-dir <path to one FraudZen run> --sims <number> <number>
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import networkx as nx
import pandas as pd

from src.data.extract import extract_fraudzen_scenario
from src.features.sim_graph_features import CALL_TYPES, LOCAL_PREFIX, _clean_id


def build_call_graph(calls: pd.DataFrame) -> nx.DiGraph:
    """Return a graph with one arrow per caller and callee, holding the number of calls and their total length."""
    arrows = calls.groupby(["caller_id", "callee_id"])["duration_seconds"].agg(["size", "sum"])
    graph = nx.DiGraph()
    for (caller, callee), arrow in arrows.iterrows():
        graph.add_edge(caller, callee, calls=int(arrow["size"]), total_seconds=int(arrow["sum"]))
    return graph


def build_call_network(
    records: pd.DataFrame,
    sim_id: str,
    window_hours: int = 24,
    max_contacts: int = 30,
    run_hours: Optional[int] = 24,
) -> dict:
    """Return the flagged SIM, its contacts and the calls between them. records must hold one run.

    nodes  one per number: id, is_local, and role, which is "flagged", "called" (the SIM called it),
           "caller" (it called the SIM) or "both"
    edges  one per caller and callee: source, target, calls, total_seconds

    If the SIM has more than max_contacts contacts, only those with the most calls are shown.
    The counts (out_contacts, in_contacts, contacts, callback_share) always cover all of them.
    """
    if records["run_id"].nunique() != 1:
        raise ValueError("records must hold exactly one run")

    work = records[["caller_id", "callee_id", "timestamp"]].copy()
    work["duration_seconds"] = (
        pd.to_numeric(records["duration_seconds"], errors="coerce").fillna(0) if "duration_seconds" in records.columns else 0
    )
    work["caller_id"] = _clean_id(work["caller_id"])
    work["callee_id"] = _clean_id(work["callee_id"])
    work["is_call"] = records["CDR_type"].isin(CALL_TYPES) if "CDR_type" in records.columns else True
    if run_hours is not None:
        work = work[work["timestamp"] < work["timestamp"].min() + pd.Timedelta(hours=run_hours)]

    sim = str(sim_id).strip().lstrip("+")
    own = work[(work["caller_id"] == sim) | (work["callee_id"] == sim)]
    if own.empty:
        raise ValueError(f"SIM {sim} has no records in this run")
    start = own["timestamp"].min()
    end = start + pd.Timedelta(hours=window_hours)

    in_window = (work["timestamp"] >= start) & (work["timestamp"] < end)
    graph = build_call_graph(work[in_window & work["is_call"] & (work["caller_id"] != work["callee_id"])])
    graph.add_node(sim)                     # a SIM without calls is still shown, alone

    called, callers = set(graph.successors(sim)), set(graph.predecessors(sim))

    def calls_with_sim(contact: str) -> int:
        return sum(graph.edges[pair]["calls"] for pair in [(sim, contact), (contact, sim)] if graph.has_edge(*pair))

    def role(number: str) -> str:
        if number == sim:
            return "flagged"
        if number in called and number in callers:
            return "both"
        return "called" if number in called else "caller"

    # Most calls first; the number breaks ties, so the result is always the same.
    shown = sorted(called | callers, key=lambda contact: (-calls_with_sim(contact), contact))[:max_contacts]
    small = graph.subgraph([sim] + shown)
    return {
        "run_id": str(records["run_id"].iloc[0]),
        "sim_id": sim,
        "window_hours": window_hours,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "out_contacts": len(called),
        "in_contacts": len(callers),
        "contacts": len(called | callers),
        "contacts_shown": len(shown),
        "callback_share": len(called & callers) / len(called) if called else None,
        "nodes": [{"id": n, "role": role(n), "is_local": n.startswith(LOCAL_PREFIX)} for n in [sim] + shown],
        "edges": [{"source": a, "target": b, **info} for a, b, info in sorted(small.edges(data=True), key=lambda e: e[:2])],
    }


# Same colours as the report figures (notebooks/02_call_network_figures.ipynb).
ROLE_STYLE = {
    "flagged": {"fillcolor": "#f47230", "shape": "circle", "label": "This SIM"},
    "called": {"fillcolor": "#c9c9c9", "shape": "circle", "label": "The SIM called them"},
    "caller": {"fillcolor": "#ffffff", "shape": "box", "label": "They called the SIM"},
    "both": {"fillcolor": "#00b894", "shape": "circle", "label": "Both called each other"},
}


def _dot_text(value) -> str:
    return '"' + str(value).replace("\\", "").replace('"', "") + '"'


def network_to_dot(network: dict, digits: int = 4) -> str:
    """Return a Graphviz DOT drawing of build_call_network's result, for st.graphviz_chart.

    Each number is shown by its last digits (the full number is in the tooltip). Arrows say how
    many calls went that way. Calls between two contacts are drawn thin and grey.
    """
    sim = network["sim_id"]
    lines = [
        "digraph {",
        "  layout=neato; overlap=false; splines=true;",
        '  node [style=filled, color="#666666", fontname="Helvetica", fontsize=10, width=0.6, fixedsize=true];',
        '  edge [color="#666666", fontname="Helvetica", fontsize=9, arrowsize=0.7];',
    ]
    for node in network["nodes"]:
        style = ROLE_STYLE[node["role"]]
        size = ', width=0.9, fontcolor="white"' if node["role"] == "flagged" else ""
        lines.append(
            f'  {_dot_text(node["id"])} [label={_dot_text(node["id"][-digits:])}, tooltip={_dot_text(node["id"])}, '
            f'shape={style["shape"]}, fillcolor="{style["fillcolor"]}"{size}];'
        )
    for edge in network["edges"]:
        with_sim = sim in (edge["source"], edge["target"])
        look = f'label="{edge["calls"]}", penwidth={min(1 + edge["calls"] / 3, 4):.1f}' if with_sim else 'color="#c9c9c9", penwidth=0.6'
        lines.append(f'  {_dot_text(edge["source"])} -> {_dot_text(edge["target"])} [{look}];')
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save the call networks of some SIMs from one FraudZen run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sims", nargs="+", required=True)
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--output", type=Path, default=Path("data/processed/call_networks.json"))
    args = parser.parse_args()
    records = extract_fraudzen_scenario(args.run_dir)
    networks = [build_call_network(records, sim, window_hours=args.window_hours) for sim in args.sims]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(networks, indent=2), encoding="utf-8")
    print(f"Saved {len(networks)} networks to {args.output}")


if __name__ == "__main__":
    main()
