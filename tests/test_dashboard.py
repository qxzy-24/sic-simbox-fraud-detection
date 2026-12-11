import pandas as pd
import pytest
import requests

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

ALERT = {"id": 1, "run_id": "run-1", "sim_id": "24400500001", "window_hours": 24, "observation_day": 1,
         "score": 0.97, "model_name": "hist_gb", "status": "open"}


class _Response:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_dashboard_draws_the_call_network_of_an_alert(tmp_path, monkeypatch):
    calls = pd.DataFrame({
        "run_id": "run-1",
        "caller_id": ["+24400500001", "+24400500001", "+24400500002", "+24400500001"],
        "callee_id": ["+24400500002", "+24400500003", "+24400500001", "+24400500001"],
        "timestamp": pd.to_datetime(["2021-03-17 00:00", "2021-03-17 01:00", "2021-03-17 02:00", "2021-03-17 03:00"]),
        "CDR_type": ["MOC", "MOC", "MOC", "DATA"],
        "duration_seconds": [30, 40, 50, 0],
    })
    path = tmp_path / "calls.csv"
    calls.to_csv(path, index=False)
    monkeypatch.setenv("CALLS_PATH", str(path))
    monkeypatch.setattr(requests, "request", lambda method, url, **kwargs: _Response([ALERT] if url.endswith("/alerts") else {}))

    app = AppTest.from_file("../dashboard/app.py", default_timeout=60).run()

    assert not app.exception
    charts = app.get("graphviz_chart")
    assert len(charts) == 1
    dot = charts[0].proto.spec
    assert '"24400500001"' in dot and '"24400500002"' in dot and '"24400500003"' in dot
    assert '"24400500001" -> "24400500001"' not in dot        # the DATA record is not a call
    assert any("called 2 numbers, called by 1" in caption.value for caption in app.caption)
