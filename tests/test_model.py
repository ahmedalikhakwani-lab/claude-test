from pathlib import Path

from noshow_iq.model import NoShowModel
from noshow_iq.preprocess import synthetic_dataset, transform_record


def test_train_returns_full_metrics():
    model = NoShowModel()
    report = model.train(synthetic_dataset(n=1200))
    d = report.to_dict()
    assert {"show", "no_show", "accuracy", "imbalance_technique"} <= d.keys()
    for cls in ("show", "no_show"):
        assert 0.0 <= d[cls]["precision"] <= 1.0
        assert 0.0 <= d[cls]["recall"] <= 1.0
        assert 0.0 <= d[cls]["f1"] <= 1.0


def test_predict_returns_risk_and_recommendation():
    model = NoShowModel()
    model.train(synthetic_dataset(n=1000))
    features = transform_record(
        {
            "Gender": "M",
            "Age": 40,
            "ScheduledDay": "2026-05-01T09:00:00Z",
            "AppointmentDay": "2026-05-20T09:00:00Z",
            "SMS_received": 0,
        }
    )
    out = model.predict(features)
    assert out["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert 0.0 <= out["probability"] <= 1.0
    assert isinstance(out["recommendation"], str) and out["recommendation"]


def test_save_and_load_roundtrip(tmp_path: Path):
    model = NoShowModel()
    model.train(synthetic_dataset(n=800))
    artifact = tmp_path / "model.joblib"
    model.save(artifact)

    reloaded = NoShowModel.load(artifact)
    assert reloaded.pipeline is not None
    features = transform_record(
        {
            "Gender": "F",
            "Age": 25,
            "ScheduledDay": "2026-05-01T09:00:00Z",
            "AppointmentDay": "2026-05-02T09:00:00Z",
            "SMS_received": 1,
        }
    )
    a = model.predict(features)
    b = reloaded.predict(features)
    assert abs(a["probability"] - b["probability"]) < 1e-9
