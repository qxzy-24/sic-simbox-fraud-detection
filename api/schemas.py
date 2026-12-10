from typing import Literal, Optional

from pydantic import BaseModel, Field


class SimRow(BaseModel):
    run_id: str
    sim_id: str
    window_hours: Literal[1, 6, 24] = 24
    observation_day: int = 1
    features: dict[str, Optional[float]]


class PredictRequest(BaseModel):
    rows: list[SimRow] = Field(min_length=1, max_length=10000)


class Prediction(BaseModel):
    run_id: str
    sim_id: str
    window_hours: int
    observation_day: int
    score: float
    is_alert: bool
    reasons: list[str] = []


class PredictResponse(BaseModel):
    model_name: str
    predictions: list[Prediction]


class StatusUpdate(BaseModel):
    status: Literal["open", "confirmed", "dismissed"]
