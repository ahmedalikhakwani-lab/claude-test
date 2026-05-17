"""Shared pytest fixtures."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

# Make sure no real Mongo URI leaks into the tests — force mongomock.
os.environ.pop("MONGO_URI", None)

from noshow_iq.api import create_app  # noqa: E402
from noshow_iq.db import Database  # noqa: E402
from noshow_iq.model import NoShowModel  # noqa: E402
from noshow_iq.preprocess import synthetic_dataset  # noqa: E402


@pytest.fixture(scope="session")
def trained_model() -> NoShowModel:
    model = NoShowModel()
    model.train(synthetic_dataset(n=1500))
    return model


@pytest.fixture()
def db() -> Database:
    # Each test gets a fresh in-memory database.
    return Database(db_name=f"test_{int(datetime.now(timezone.utc).timestamp() * 1e6)}")


@pytest.fixture()
def client(trained_model, db) -> TestClient:
    app = create_app(database=db, model=trained_model)
    return TestClient(app)


@pytest.fixture()
def sample_payload() -> dict:
    return {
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
