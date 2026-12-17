import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from api import db, explain
from api.case_summaries import (
    create_alert_case_summary,
    review_alert_case_summary,
)
from api.schemas import (
    PredictRequest,
    PredictResponse,
    StatusUpdate,
    SummaryGenerateRequest,
    SummaryReviewRequest,
)

WINDOWS = (1, 6, 24)
BUDGET = int(os.getenv("DAILY_ALERT_BUDGET", "10"))


def load_models():
    """Return {window_hours: bundle} for the bundles saved by pipeline.save_checkpoint.

    MODEL_PATH loads one bundle for every window. Otherwise the API loads
    MODEL_DIR/<MODEL_NAME>_<hours>h.joblib for each window that has a file.
    """
    single = os.getenv("MODEL_PATH")
    if single:
        path = Path(single)
        return {None: joblib.load(path)} if path.exists() else {}
    folder = Path(os.getenv("MODEL_DIR", "models/checkpoints/boosting"))
    name = os.getenv("MODEL_NAME", "xgboost")
    return {
        hours: joblib.load(folder / f"{name}_{hours}h.joblib")
        for hours in WINDOWS
        if (folder / f"{name}_{hours}h.joblib").exists()
    }


def threshold_of(bundle) -> float:
    """The threshold chosen on validation for this model, else ALERT_THRESHOLD (default 0.5)."""
    saved = bundle.get("metadata", {}).get("threshold") if bundle else None
    return float(saved) if saved is not None else float(os.getenv("ALERT_THRESHOLD", "0.5"))


def score(models, rows):
    """Return (model name, scores, thresholds, explanations), one entry per row."""
    n = len(rows)
    if not models:
        if os.getenv("DEMO_MODEL") != "1":
            raise HTTPException(503, "No model loaded. Add the model files or set DEMO_MODEL=1.")
        fake = [min(1.0, (r.features.get("out_contacts") or 0) / 50) for r in rows]
        return "DEMO (not a real model)", fake, [threshold_of(None)] * n, [None] * n

    scores, thresholds, explanations = [0.0] * n, [0.0] * n, [None] * n
    names = set()
    for hours in sorted({r.window_hours for r in rows}):
        bundle = models.get(hours, models.get(None))
        if bundle is None:
            raise HTTPException(422, f"No model for the {hours}h window. Loaded: {sorted(h for h in models if h is not None)}")
        trained = bundle.get("metadata", {}).get("window_hours")
        if trained and trained != hours:
            raise HTTPException(422, f"Model was trained on the {trained}h window only.")
        index = [i for i, r in enumerate(rows) if r.window_hours == hours]
        cols = bundle["feature_cols"]
        for i in index:
            missing = [c for c in cols if c not in rows[i].features]
            if missing:
                raise HTTPException(422, f"SIM {rows[i].sim_id} is missing features: {missing}")
        X = pd.DataFrame([rows[i].features for i in index])[cols].astype(float)
        name = bundle.get("metadata", {}).get("model_name", "model")
        names.add(name)
        probs = bundle["pipeline"].predict_proba(X)[:, 1]
        cut = threshold_of(bundle)
        for i, p in zip(index, probs):
            scores[i], thresholds[i] = float(p), cut

        alert_pos = [k for k, p in enumerate(probs) if p >= cut]
        if alert_pos and explain.can_explain(bundle["pipeline"]):
            ids = [rows[index[k]].model_dump(include={"run_id", "sim_id", "window_hours"}) for k in alert_pos]
            found = explain.explain(bundle["pipeline"], X.iloc[alert_pos].reset_index(drop=True),
                                    probs[alert_pos], cut, name, ids)
            for k, e in zip(alert_pos, found):
                explanations[index[k]] = e
    return "+".join(sorted(names)), scores, thresholds, explanations


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    app.state.models = load_models()
    yield


app = FastAPI(title="Voyager SIM-box detection", lifespan=lifespan)


@app.get("/health")
def health():
    models = app.state.models
    return {
        "status": "ok",
        "model_loaded": bool(models),
        "windows": sorted(h for h in models if h is not None) if models else [],
        "thresholds": {str(h): threshold_of(b) for h, b in models.items()},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    name, scores, thresholds, explanations = score(app.state.models, request.rows)
    out, to_save = [], []
    for row, value, cut, explanation in zip(request.rows, scores, thresholds, explanations):
        item = row.model_dump(exclude={"features"})
        item.update(score=value, threshold=cut, is_alert=bool(value >= cut),
                    reasons=explain.reasons(explanation), explanation=explanation)
        if item["is_alert"]:
            to_save.append({**item, "model_name": name})
        out.append(item)
    db.save_alerts(to_save)          # one database connection for the whole batch
    return {"model_name": name, "predictions": out}


@app.get("/alerts")
def alerts():
    """Alerts of every status, highest score first, limited to the top N per run, day and window.

    Confirmed and dismissed alerts count toward the limit.
    """
    used, out = {}, []
    for a in db.list_alerts():
        key = (a["run_id"], a["observation_day"], a["window_hours"])
        used[key] = used.get(key, 0) + 1
        if used[key] <= BUDGET:
            out.append({**a, "reasons": explain.reasons(a.get("explanation"))})
    return out


@app.patch("/alerts/{alert_id}")
def review(alert_id: int, update: StatusUpdate):
    if not db.set_status(alert_id, update.status):
        raise HTTPException(404, "Alert not found")
    return {"id": alert_id, "status": update.status}




@app.post("/alerts/{alert_id}/summary")
def generate_alert_summary(
    alert_id: int,
    request: SummaryGenerateRequest,
):
    """
    Generate a summary from the alert's saved SHAP evidence.

    The existing summary is returned if one has already been generated.
    """

    alert = db.get_alert(alert_id)

    if alert is None:
        raise HTTPException(404, "Alert not found")

    existing = alert.get("summary")

    if existing is not None:
        return existing

    try:
        summary = create_alert_case_summary(
            alert,
            enable_llm=request.use_llm,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from None

    saved = db.save_summary_if_absent(
        alert_id,
        summary,
    )

    if not saved:
        current = db.get_alert(alert_id)

        if current is None:
            raise HTTPException(404, "Alert not found")

        if current.get("summary") is not None:
            return current["summary"]

        raise HTTPException(
            409,
            "Summary could not be saved.",
        )

    return summary




@app.get("/alerts/{alert_id}/summary")
def get_alert_summary(alert_id: int):
    alert = db.get_alert(alert_id)

    if alert is None:
        raise HTTPException(404, "Alert not found")

    summary = alert.get("summary")

    if summary is None:
        raise HTTPException(
            404,
            "No summary has been generated for this alert.",
        )

    return summary



@app.patch("/alerts/{alert_id}/summary")
def review_alert_summary(
    alert_id: int,
    request: SummaryReviewRequest,
):
    """
    Review summary text only.

    This does not confirm or dismiss fraud.
    """

    alert = db.get_alert(alert_id)

    if alert is None:
        raise HTTPException(404, "Alert not found")

    existing = alert.get("summary")

    if existing is None:
        raise HTTPException(
            404,
            "No summary has been generated for this alert.",
        )

    try:
        reviewed = review_alert_case_summary(
            existing,
            decision=request.decision,
            reviewer=request.reviewer,
            notes=request.notes,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from None

    saved = db.save_reviewed_summary(
        alert_id,
        reviewed,
    )

    if not saved:
        raise HTTPException(
            409,
            "Summary changed or was already reviewed.",
        )

    return reviewed
