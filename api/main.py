import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from api import db
from api.schemas import PredictRequest, PredictResponse, StatusUpdate

THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.5"))
BUDGET = int(os.getenv("DAILY_ALERT_BUDGET", "10"))


def load_model():
    """Return the checkpoint bundle saved by pipeline.save_checkpoint, or None."""
    path = Path(os.getenv("MODEL_PATH", "models/checkpoints/final.joblib"))
    return joblib.load(path) if path.exists() else None


def score(bundle, rows):
    """Return (model_name, scores). DEMO_MODEL=1 gives fake scores for UI testing only."""
    if bundle is None:
        if os.getenv("DEMO_MODEL") != "1":
            raise HTTPException(503, "No model loaded. Add final.joblib or set DEMO_MODEL=1.")
        fake = [min(1.0, (r.features.get("out_contacts") or 0) / 50) for r in rows]
        return "DEMO (not a real model)", fake

    cols = bundle["feature_cols"]
    meta = bundle.get("metadata", {})
    for r in rows:
        missing = [c for c in cols if c not in r.features]
        if missing:
            raise HTTPException(422, f"SIM {r.sim_id} is missing features: {missing}")
        trained = meta.get("window_hours")
        if trained and r.window_hours != trained:
            raise HTTPException(422, f"Model was trained on the {trained}h window only.")
    X = pd.DataFrame([r.features for r in rows])[cols].astype(float).replace({None: np.nan})
    return meta.get("model_name", "model"), bundle["pipeline"].predict_proba(X)[:, 1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    app.state.bundle = load_model()
    yield


app = FastAPI(title="Voyager SIM-box detection", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.bundle is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    name, scores = score(app.state.bundle, request.rows)
    out = []
    for row, value in zip(request.rows, scores):
        item = row.model_dump(exclude={"features"})
        item.update(score=float(value), is_alert=bool(value >= THRESHOLD), reasons=[])
        if item["is_alert"]:
            db.save_alert({**item, "model_name": name})
        out.append(item)
    return {"model_name": name, "predictions": out}


@app.get("/alerts")
def alerts():
    """Open and reviewed alerts, limited to the top N per run, day and window."""
    used, out = {}, []
    for a in db.list_alerts():
        key = (a["run_id"], a["observation_day"], a["window_hours"])
        used[key] = used.get(key, 0) + 1
        if used[key] <= BUDGET:
            out.append(a)
    return out


@app.patch("/alerts/{alert_id}")
def review(alert_id: int, update: StatusUpdate):
    if not db.set_status(alert_id, update.status):
        raise HTTPException(404, "Alert not found")
    return {"id": alert_id, "status": update.status}
