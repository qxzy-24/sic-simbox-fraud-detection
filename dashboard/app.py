import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets "streamlit run dashboard/app.py" import src
from src.features.call_network import build_call_network, network_to_dot  # noqa: E402

API = os.getenv("API_URL", "http://localhost:8000")
# Optional CSV of call records for the network view, used when nothing is uploaded
# (columns run_id, caller_id, callee_id, timestamp, and optionally CDR_type and duration_seconds).
CALLS_PATH = os.getenv("CALLS_PATH")
KEYS = ["run_id", "sim_id", "window_hours", "observation_day"]


def call(method, path, **kwargs):
    try:
        response = requests.request(method, API + path, timeout=60, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        detail = error.response.text if error.response is not None else str(error)
        st.error(f"API request failed: {detail}")
        st.stop()


@st.cache_data
def load_calls(source):
    calls = pd.read_csv(source, dtype={"run_id": str, "caller_id": str, "callee_id": str})
    calls["timestamp"] = pd.to_datetime(calls["timestamp"], utc=True, errors="coerce")
    return calls


def pdf_report(alert):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    pdf.cell(0, 10, "SIM-box alert report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    for key, value in alert.items():
        text = f"{key}: {value}".encode("latin-1", "replace").decode("latin-1")
        pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


st.set_page_config(page_title="Voyager alerts", layout="wide")
st.title("SIM-box alerts")

with st.sidebar:
    upload = st.file_uploader("Score a feature table (CSV)", type="csv")
    if upload and st.button("Score SIMs"):
        table = pd.read_csv(upload, dtype={"run_id": str, "sim_id": str})
        skip = set(KEYS) | {"fraud_label", "is_fraud", "split", "first_activity",
                            "run_end", "observed_hours", "is_window_complete", "seen_in_train"}
        features = [c for c in table.columns if c not in skip]
        rows = []
        for record in table.astype(object).where(table.notna(), None).to_dict("records"):
            row = {k: record[k] for k in KEYS if k in record}
            row["features"] = {c: record[c] for c in features}
            rows.append(row)
        result = call("POST", "/predict", json={"rows": rows})
        found = sum(p["is_alert"] for p in result["predictions"])
        st.success(f"{found} alerts from {len(rows)} rows ({result['model_name']})")
    calls_file = st.file_uploader("Call records for network view (CSV)", type="csv")

alerts = call("GET", "/alerts")
if not alerts:
    st.info("No alerts yet. Upload a feature table in the sidebar to score SIMs.")
    st.stop()

table = pd.DataFrame(alerts)
st.dataframe(table, hide_index=True, width="stretch")

by_id = {a["id"]: a for a in alerts}
chosen = st.selectbox(
    "Review alert", list(by_id),
    format_func=lambda i: f"{by_id[i]['sim_id']} (score {by_id[i]['score']:.2f}, {by_id[i]['status']})",
)
alert = by_id[chosen]

confirm, dismiss, report = st.columns(3)
for column, label, status in [(confirm, "Confirm fraud", "confirmed"), (dismiss, "Dismiss", "dismissed")]:
    if column.button(label):
        call("PATCH", f"/alerts/{chosen}", json={"status": status})
        st.rerun()
report.download_button("Download PDF", pdf_report(alert), f"alert_{chosen}.pdf", "application/pdf")

st.subheader("Why it was flagged")
st.caption("Explanations are not connected yet.")

st.subheader("Call network")
source = calls_file if calls_file is not None else CALLS_PATH
if source is None:
    st.caption("Upload call records in the sidebar to see this SIM's contacts.")
else:
    calls = load_calls(source)
    run_calls = calls[calls["run_id"] == str(alert["run_id"])]
    if run_calls.empty:
        st.caption(f"No call records for run {alert['run_id']} in the call records file.")
    else:
        try:
            network = build_call_network(run_calls, alert["sim_id"], window_hours=int(alert["window_hours"]))
        except (KeyError, ValueError) as error:
            st.caption(f"No call network for this SIM: {error}")
        else:
            share = network["callback_share"]
            shown = "" if network["contacts_shown"] == network["contacts"] else (
                f" Showing the {network['contacts_shown']} contacts with the most calls."
            )
            st.caption(
                f"First {network['window_hours']} h after the SIM's first activity, voice calls only: "
                f"called {network['out_contacts']} numbers, called by {network['in_contacts']}, "
                f"callback share {'none' if share is None else f'{share:.0%}'}.{shown}"
            )
            st.graphviz_chart(network_to_dot(network))
            st.caption(
                "Orange: this SIM. Grey: the SIM called them. White box: they called the SIM. "
                "Green: both called each other. Numbers on arrows are calls. Thin grey arrows are calls between contacts."
            )
            with st.expander("Network data (JSON)"):
                st.json(network)
