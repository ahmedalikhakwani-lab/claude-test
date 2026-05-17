"""Pydantic request/response schemas for the FastAPI app."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class AppointmentIn(BaseModel):
    gender: str = Field(..., description="M or F")
    age: int = Field(..., ge=0, le=110)
    scheduled_day: datetime
    appointment_day: datetime
    scholarship: int = Field(0, ge=0, le=1)
    hypertension: int = Field(0, ge=0, le=1)
    diabetes: int = Field(0, ge=0, le=1)
    alcoholism: int = Field(0, ge=0, le=1)
    handicap: int = Field(0, ge=0, le=1)
    sms_received: int = Field(0, ge=0, le=1)
    neighbourhood: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "F",
                "age": 34,
                "scheduled_day": "2026-05-10T09:00:00Z",
                "appointment_day": "2026-05-17T09:00:00Z",
                "scholarship": 0,
                "hypertension": 0,
                "diabetes": 0,
                "alcoholism": 0,
                "handicap": 0,
                "sms_received": 1,
                "neighbourhood": "JARDIM CAMBURI",
            }
        }
    }


class PredictionOut(BaseModel):
    risk_level: str
    probability: float
    recommendation: str
    timestamp: datetime


class HealthOut(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    version: str
