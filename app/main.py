import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mlops.monitoring import METRICS, log_prediction
from src.features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ETA_VERSION = "eta-1.0"
CANCEL_VERSION = "cancel-1.0"
REFUSAL = "I don't have information about that. Please contact support."


class OrderRequest(BaseModel):
    restaurant_id: int
    order_ts: datetime
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    rider_load: Optional[float] = Field(default=None, ge=0)
    prep_time_min: Optional[float] = Field(default=None, ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def order_to_frame(order):
    data = order.model_dump()
    data["order_ts"] = str(order.order_ts)
    for key in ("rider_load", "prep_time_min"):
        if data[key] is None:
            data[key] = float("nan")
    return pd.DataFrame([data])


@asynccontextmanager
async def lifespan(app):
    app.state.eta = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
    app.state.cancel = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")
    app.state.threshold = json.loads((MODELS_DIR / "cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]
    yield


app = FastAPI(title="Order intelligence service", lifespan=lifespan)


@app.get("/")
def welcome():
    return {"message": "Welcome to the order intelligence service. See /docs for the API."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": type(app.state.eta[-1]).__name__, "version": ETA_VERSION},
            "cancel_risk": {"name": type(app.state.cancel[-1]).__name__, "version": CANCEL_VERSION},
        },
        "cancel_threshold": app.state.threshold,
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest):
    start = time.perf_counter()
    try:
        eta = float(app.state.eta.predict(order_to_frame(order))[0])
    except Exception as exc:
        METRICS.record((time.perf_counter() - start) * 1000, error=True)
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    latency = (time.perf_counter() - start) * 1000
    METRICS.record(latency)
    log_prediction(ETA_VERSION, "/predict/eta", round(eta, 3), None, latency)
    return {"eta_minutes": eta, "model_version": ETA_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest):
    start = time.perf_counter()
    try:
        probability = float(app.state.cancel.predict_proba(order_to_frame(order))[0, 1])
    except Exception as exc:
        METRICS.record((time.perf_counter() - start) * 1000, error=True)
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    threshold = app.state.threshold
    flag = int(probability >= threshold)
    latency = (time.perf_counter() - start) * 1000
    METRICS.record(latency, flagged=bool(flag))
    log_prediction(CANCEL_VERSION, "/predict/cancel-risk", flag, round(max(probability, 1 - probability), 4), latency)
    return {"cancel_probability": probability, "flag": flag, "threshold": threshold, "model_version": CANCEL_VERSION}


@app.post("/support/ask")
def support_ask(request: SupportRequest):
    start = time.perf_counter()
    question = request.question
    decisions = {"input_level1": None, "input_level2": None, "retrieval": "not_run", "threshold": "not_run", "output_guard": "not_run"}
    similarity = None
    answer_text, refused, sources = REFUSAL, True, []

    from guardrails.input_guard import keyword_check, model_check

    decisions["input_level1"] = "block" if keyword_check(question) else "allow"
    if decisions["input_level1"] == "allow":
        decisions["input_level2"] = "block" if model_check(question) else "allow"
    blocked = "block" in (decisions["input_level1"], decisions["input_level2"])

    if not blocked:
        try:
            from app.rag import answer

            result = answer(question, k=5, threshold=0.30)
            similarity = result.get("top_dense_similarity")
            refused = bool(result.get("refused", False))
            answer_text = result.get("answer", REFUSAL)
            sources = [s.get("doc_id") for s in result.get("sources", [])]
            decisions["retrieval"] = "ok"
            decisions["threshold"] = "refused" if refused else "passed"
        except Exception:
            decisions["retrieval"] = "unavailable"
            answer_text, refused, sources = REFUSAL, True, []

    from guardrails.output_guard import sanitize_output

    cleaned = sanitize_output(answer_text)
    decisions["output_guard"] = "modified" if cleaned != answer_text else "unchanged"

    latency = (time.perf_counter() - start) * 1000
    METRICS.record(latency)
    log_prediction("support-1.0", "/support/ask", "refused" if refused else "answered", similarity, latency)
    return {"answer": cleaned, "refused": refused, "sources": sources, "guardrails": decisions}