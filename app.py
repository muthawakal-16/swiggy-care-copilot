"""Local, single-process FastAPI entry point. Use one worker for in-memory sessions."""
from datetime import date
from threading import RLock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agent import run_agent
from src.memory import Memory
from src.predict import MODEL_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="2.0")
sessions: dict[str, Memory] = {}
session_lock = RLock()
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CleanOrder(Payload):
    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C[0-9]{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: Text
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(gt=0)
    order_value_inr: int = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool


class Ticket(Payload):
    text: Text


class Question(Payload):
    message: Text
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")


@app.get("/health")
def health():
    load_model(MODEL_VERSION)
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: CleanOrder):
    try:
        prob = predict_one(order.model_dump(mode="json"))
    except (ValueError, OverflowError) as exc:
        raise HTTPException(422, "Invalid cleaned order fields") from exc
    return {"risk_probability": prob, "threshold": RISK_THRESHOLD, "is_risky": prob >= RISK_THRESHOLD}


@app.post("/triage")
def triage(ticket: Ticket):
    if not any(c.isalpha() for c in ticket.text):
        raise HTTPException(422, "Please enter a ticket in words.")
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(question: Question):
    # Serialize turns to keep each session's previous-message view consistent.
    with session_lock:
        memory = sessions.setdefault(question.session_id, Memory())
        result = run_agent(question.message, memory)
    body = {"answer": result["answer"], "trace": result["trace"]}
    if result["source"] == "validation":
        raise HTTPException(404 if result["trace"] else 422, detail=body)
    return body
