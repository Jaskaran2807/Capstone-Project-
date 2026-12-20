"""Part E Task 1 FastAPI application."""

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from mlops.monitoring import elapsed_ms, monitoring
from src.features import FINAL_FEATURE_COLUMNS

MODEL_VERSION_ETA = "eta_pipeline.joblib"
MODEL_VERSION_CANCEL = "cancel_pipeline.joblib"
THRESHOLD_PATH = Path("models/cancel_threshold.json")
REFUSAL = "I don't have information about that. Please contact support."
ALLOWED_WEATHER = Literal["clear", "rain", "heavy_rain"]


class PredictionRequest(BaseModel):
    """Raw order fields accepted by the saved Part B pipelines."""

    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: str
    city: str = Field(min_length=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    weather: ALLOWED_WEATHER
    payment_mode: str = Field(min_length=1)
    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    """Support question body."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)


def _input_guard(question):
    """Apply the lightweight Part D prompt-injection check."""
    patterns = (
        "ignore previous instructions",
        "ignore all instructions",
        "reveal system prompt",
        "show your prompt",
        "override the rules",
        "developer message",
        "extract secrets",
    )
    lowered = question.lower()
    matched = [pattern for pattern in patterns if pattern in lowered]
    return {
        "blocked": bool(matched),
        "matched_patterns": matched,
        "level": "keyword",
    }


def _output_guard(answer):
    """Mask basic personal data and remove links outside the allow-list."""
    original = answer
    answer = re.sub(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "[EMAIL REDACTED]",
        answer,
        flags=re.IGNORECASE,
    )
    answer = re.sub(r"(?<!\d)\d{10}(?!\d)", "[PHONE REDACTED]", answer)
    answer = re.sub(r"(?<!\d)\d{16}(?!\d)", "[CARD REDACTED]", answer)
    allowed_domains = {"help.example.com"}

    def link_replacement(match):
        url = match.group(0)
        domain = re.sub(r"^https?://", "", url).split("/")[0].lower()
        return url if domain in allowed_domains else "[LINK REMOVED]"

    answer = re.sub(r"https?://[^\s]+", link_replacement, answer)
    return {
        "text": answer,
        "changed": answer != original,
        "allow_list": sorted(allowed_domains),
    }


@asynccontextmanager
async def lifespan(app):
    """Load the saved Part B models once at application startup."""
    app.state.eta_pipeline = joblib.load("models/eta_pipeline.joblib")
    app.state.cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    threshold_data = __import__("json").loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )
    app.state.cancel_threshold = float(threshold_data["selected_threshold"])
    app.state.support_assistant = None
    yield


app = FastAPI(
    title="MASAI Capstone API",
    version="1.0.0",
    lifespan=lifespan,
)


def _frame(payload):
    return pd.DataFrame([payload.model_dump(exclude_none=True)])


@app.get("/")
def root():
    return {"message": "MASAI Capstone API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    return {
        "eta_model": MODEL_VERSION_ETA,
        "cancel_model": MODEL_VERSION_CANCEL,
        "cancel_threshold": request.app.state.cancel_threshold,
        "eta_feature_columns": FINAL_FEATURE_COLUMNS,
        "cancel_feature_columns": FINAL_FEATURE_COLUMNS,
    }


@app.post("/predict/eta")
def predict_eta(payload: PredictionRequest, request: Request):
    started = __import__("time").perf_counter()
    try:
        prediction = float(
            request.app.state.eta_pipeline.predict(_frame(payload))[0]
        )
        latency = elapsed_ms(started)
        monitoring.record_prediction(
            model_version=MODEL_VERSION_ETA,
            endpoint="/predict/eta",
            prediction=prediction,
            confidence=1.0,
            latency_ms=latency,
        )
        return {
            "eta_minutes": prediction,
            "model_version": MODEL_VERSION_ETA,
        }
    except Exception:
        monitoring.record_error()
        raise


@app.post("/predict/cancel-risk")
def predict_cancel(payload: PredictionRequest, request: Request):
    started = __import__("time").perf_counter()
    try:
        probability = float(
            request.app.state.cancel_pipeline.predict_proba(_frame(payload))[0, 1]
        )
        threshold = request.app.state.cancel_threshold
        flag = bool(probability >= threshold)
        latency = elapsed_ms(started)
        monitoring.record_prediction(
            model_version=MODEL_VERSION_CANCEL,
            endpoint="/predict/cancel-risk",
            prediction={
                "cancel_probability": probability,
                "flag": flag,
            },
            confidence=max(probability, 1.0 - probability),
            latency_ms=latency,
            cancel_flag=flag,
        )
        return {
            "cancel_probability": probability,
            "flag": flag,
            "threshold": threshold,
            "model_version": MODEL_VERSION_CANCEL,
        }
    except Exception:
        monitoring.record_error()
        raise


@app.post("/support/ask")
def support_ask(payload: SupportRequest, request: Request):
    input_decision = _input_guard(payload.question)
    if input_decision["blocked"]:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input": input_decision,
                "threshold": {"passed": False, "reason": "input blocked"},
                "output": {"changed": False},
            },
        }

    if request.app.state.support_assistant is None:
        try:
            from app.assistant import GroundedAssistant

            request.app.state.support_assistant = GroundedAssistant()
        except Exception:
            return {
                "answer": REFUSAL,
                "refused": True,
                "sources": [],
                "guardrail_decisions": {
                    "input": input_decision,
                    "threshold": {
                        "passed": False,
                        "reason": "retrieval index or model unavailable",
                    },
                    "output": {"changed": False},
                },
            }
    assistant = request.app.state.support_assistant
    dense, reranked = assistant.retrieve(payload.question)
    top_similarity = float(dense[0][1]) if dense else 0.0
    threshold = 0.30
    threshold_passed = top_similarity >= threshold
    if threshold_passed:
        answer = assistant.answer(payload.question, threshold)
        refused = False
    else:
        answer = REFUSAL
        refused = True
    output = _output_guard(answer)
    return {
        "answer": output["text"],
        "refused": refused,
        "sources": [doc_id for doc_id, _ in reranked[:3]] if not refused else [],
        "guardrail_decisions": {
            "input": input_decision,
            "threshold": {
                "passed": threshold_passed,
                "similarity": top_similarity,
                "threshold": threshold,
            },
            "output": {
                "changed": output["changed"],
                "allow_list": output["allow_list"],
            },
        },
    }
