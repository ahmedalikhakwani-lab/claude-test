"""Preprocessing for the Medical Appointment No-Shows dataset.

The Kaggle CSV has several quirks:
  - The target column is named "No-show" with a hyphen (breaks attribute access).
  - "Hipertension" and "Handcap" are misspelled.
  - Some Age values are negative or implausibly large (>110).
  - Dates are ISO strings with timezone suffixes.

This module normalises all of that and engineers two new features:
  - days_in_advance: days between ScheduledDay and AppointmentDay.
  - age_group     : ordinal bucket (child/teen/adult/senior).
"""
from __future__ import annotations

from typing import Dict, List, Union

import numpy as np
import pandas as pd


COLUMN_RENAME = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",
    "SMS_received": "sms_received",
    "No-show": "no_show",
}

FEATURE_COLUMNS: List[str] = [
    "age",
    "gender_male",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "sms_received",
    "days_in_advance",
    "age_group",
    "is_same_day",
    "weekday_appointment",
]

AGE_GROUP_ORDER = {"child": 0, "teen": 1, "adult": 2, "senior": 3}


def _bucket_age(age: float) -> int:
    if age < 13:
        return AGE_GROUP_ORDER["child"]
    if age < 20:
        return AGE_GROUP_ORDER["teen"]
    if age < 60:
        return AGE_GROUP_ORDER["adult"]
    return AGE_GROUP_ORDER["senior"]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Kaggle dataframe and add engineered features.

    Returns a new dataframe with FEATURE_COLUMNS plus a `no_show` target
    column (1 = patient missed the appointment, 0 = showed up).
    """
    df = df.rename(columns=COLUMN_RENAME).copy()

    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"], utc=True, errors="coerce")
    df["appointment_day"] = pd.to_datetime(df["appointment_day"], utc=True, errors="coerce")

    # Drop rows missing either date — we cannot compute days_in_advance for them.
    df = df.dropna(subset=["scheduled_day", "appointment_day"]).copy()

    # Age sanity: the dataset contains -1 and values up to 115. Clip to a
    # reasonable human range and drop the rest.
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df[(df["age"] >= 0) & (df["age"] <= 110)].copy()

    df["gender_male"] = (df["gender"].astype(str).str.upper() == "M").astype(int)

    df["days_in_advance"] = (
        df["appointment_day"].dt.normalize() - df["scheduled_day"].dt.normalize()
    ).dt.days
    # Negative days_in_advance means the appointment was scheduled after it
    # happened — that is corrupt; clip to zero.
    df["days_in_advance"] = df["days_in_advance"].clip(lower=0)

    df["is_same_day"] = (df["days_in_advance"] == 0).astype(int)
    df["weekday_appointment"] = df["appointment_day"].dt.weekday  # 0=Mon ... 6=Sun
    df["age_group"] = df["age"].apply(_bucket_age).astype(int)

    for col in ["scholarship", "hypertension", "diabetes", "alcoholism", "handicap", "sms_received"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    if "no_show" in df.columns:
        df["no_show"] = (df["no_show"].astype(str).str.strip().str.lower() == "yes").astype(int)

    keep = FEATURE_COLUMNS + (["no_show"] if "no_show" in df.columns else [])
    return df[keep].reset_index(drop=True)


def transform_record(record: Dict[str, Union[str, int, float]]) -> pd.DataFrame:
    """Turn one raw appointment record (API input) into a 1-row feature frame.

    Accepts both raw Kaggle field names (Hipertension, No-show, etc.) and the
    cleaned snake_case names. Missing optional flags default to 0.
    """
    normalised: Dict[str, Union[str, int, float]] = {}
    for k, v in record.items():
        normalised[COLUMN_RENAME.get(k, k)] = v

    age = float(normalised.get("age", 0))
    if age < 0 or age > 110:
        raise ValueError(f"age must be between 0 and 110, got {age}")

    scheduled = pd.to_datetime(normalised.get("scheduled_day"), utc=True, errors="coerce")
    appointment = pd.to_datetime(normalised.get("appointment_day"), utc=True, errors="coerce")
    if pd.isna(scheduled) or pd.isna(appointment):
        raise ValueError("scheduled_day and appointment_day are required ISO dates")

    days_in_advance = max(
        (appointment.normalize() - scheduled.normalize()).days, 0
    )

    gender = str(normalised.get("gender", "F")).upper()

    row = {
        "age": age,
        "gender_male": int(gender == "M"),
        "scholarship": int(normalised.get("scholarship", 0)),
        "hypertension": int(normalised.get("hypertension", 0)),
        "diabetes": int(normalised.get("diabetes", 0)),
        "alcoholism": int(normalised.get("alcoholism", 0)),
        "handicap": int(normalised.get("handicap", 0)),
        "sms_received": int(normalised.get("sms_received", 0)),
        "days_in_advance": days_in_advance,
        "age_group": _bucket_age(age),
        "is_same_day": int(days_in_advance == 0),
        "weekday_appointment": int(appointment.weekday()),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def synthetic_dataset(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Generate a small synthetic dataset shaped like the cleaned data.

    Used for tests and for training when the real CSV is not yet downloaded.
    The label is correlated with `days_in_advance` and `sms_received` so a
    model can actually learn something.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(0, 95, size=n)
    days = rng.integers(0, 90, size=n)
    sms = rng.integers(0, 2, size=n)
    scholarship = rng.integers(0, 2, size=n)
    hypertension = rng.integers(0, 2, size=n)
    diabetes = rng.integers(0, 2, size=n)
    alcoholism = rng.integers(0, 2, size=n)
    handicap = rng.integers(0, 2, size=n)
    gender_male = rng.integers(0, 2, size=n)
    weekday = rng.integers(0, 7, size=n)

    # Probability of no-show grows with waiting days and shrinks with SMS.
    logit = -1.6 + 0.04 * days - 0.6 * sms + 0.01 * (age - 35)
    p_noshow = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p_noshow).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "gender_male": gender_male,
            "scholarship": scholarship,
            "hypertension": hypertension,
            "diabetes": diabetes,
            "alcoholism": alcoholism,
            "handicap": handicap,
            "sms_received": sms,
            "days_in_advance": days,
            "age_group": [_bucket_age(a) for a in age],
            "is_same_day": (days == 0).astype(int),
            "weekday_appointment": weekday,
            "no_show": y,
        }
    )
    return df
