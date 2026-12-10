import pytest
from fastapi.testclient import TestClient

from api.main import app

ROW = {"run_id": "r1", "sim_id": "s1", "features": {"out_contacts": 45}}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("MODEL_PATH", "does-not-exist.joblib")
    monkeypatch.setenv("DEMO_MODEL", "1")
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": False}


def test_predict_and_review(client):
    assert client.post("/predict", json={"rows": [ROW]}).json()["predictions"][0]["is_alert"]
    alert_id = client.get("/alerts").json()[0]["id"]
    client.patch(f"/alerts/{alert_id}", json={"status": "confirmed"})
    client.post("/predict", json={"rows": [ROW]})
    assert client.get("/alerts").json()[0]["status"] == "confirmed"


def test_no_model(client, monkeypatch):
    monkeypatch.delenv("DEMO_MODEL")
    assert client.post("/predict", json={"rows": [ROW]}).status_code == 503
