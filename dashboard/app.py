import os

import pandas as pd
import requests
import streamlit as st
from fpdf import FPDF

API = os.getenv("API_URL", "http://localhost:8000")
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
if calls_file is None:
    st.caption("Upload call records in the sidebar to see this SIM's contacts.")
else:
    calls_file.seek(0)
    calls = pd.read_csv(calls_file, dtype=str)
    sim = alert["sim_id"].lstrip("+")
    for column in ["caller_id", "callee_id"]:
        calls[column] = calls[column].str.strip().str.lstrip("+")
    mine = calls[(calls["run_id"] == alert["run_id"])
                 & ((calls["caller_id"] == sim) | (calls["callee_id"] == sim))]
    links = mine.groupby(["caller_id", "callee_id"]).size().nlargest(30)
    if links.empty:
        st.caption("No calls found for this SIM in the uploaded file.")
    else:
        quote = lambda s: '"' + str(s).replace('\\', '').replace('"', '') + '"'
        edges = [f"{quote(a)} -> {quote(b)} [label={n}];" for (a, b), n in links.items()]
        st.graphviz_chart("digraph { rankdir=LR; " + " ".join(edges) + " }")
