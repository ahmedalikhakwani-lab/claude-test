import pandas as pd
import pytest

from noshow_iq.preprocess import (
    FEATURE_COLUMNS,
    clean_dataframe,
    transform_record,
)


def _raw_row(**overrides):
    row = {
        "PatientId": 1.0,
        "AppointmentID": 1,
        "Gender": "F",
        "ScheduledDay": "2016-04-29T18:38:08Z",
        "AppointmentDay": "2016-04-29T00:00:00Z",
        "Age": 62,
        "Neighbourhood": "JARDIM DA PENHA",
        "Scholarship": 0,
        "Hipertension": 1,
        "Diabetes": 0,
        "Alcoholism": 0,
        "Handcap": 0,
        "SMS_received": 0,
        "No-show": "No",
    }
    row.update(overrides)
    return row


def test_clean_dataframe_renames_columns_and_adds_features():
    df = pd.DataFrame([_raw_row(), _raw_row(Age=30, **{"No-show": "Yes"})])
    out = clean_dataframe(df)

    assert list(out.columns) == FEATURE_COLUMNS + ["no_show"]
    assert out["no_show"].tolist() == [0, 1]
    # days_in_advance must be non-negative
    assert (out["days_in_advance"] >= 0).all()


def test_clean_dataframe_drops_invalid_ages():
    df = pd.DataFrame(
        [
            _raw_row(Age=-1),
            _raw_row(Age=200),
            _raw_row(Age=45),
        ]
    )
    out = clean_dataframe(df)
    assert len(out) == 1
    assert out.iloc[0]["age"] == 45


def test_transform_record_handles_raw_kaggle_names():
    record = _raw_row(Age=20, **{"No-show": "Yes"})
    features = transform_record(record)
    assert features.shape == (1, len(FEATURE_COLUMNS))
    assert features.iloc[0]["age"] == 20


def test_transform_record_rejects_bad_age():
    record = _raw_row(Age=-5)
    with pytest.raises(ValueError):
        transform_record(record)
