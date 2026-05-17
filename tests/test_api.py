def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_risk(client, sample_payload):
    res = client.post("/predict", json=sample_payload)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["recommendation"]
    assert body["timestamp"]


def test_predict_rejects_invalid_age(client, sample_payload):
    bad = dict(sample_payload, age=-5)
    res = client.post("/predict", json=bad)
    assert res.status_code == 422


def test_history_returns_recent_predictions(client, sample_payload):
    client.post("/predict", json=sample_payload)
    client.post("/predict", json={**sample_payload, "age": 70})
    res = client.get("/history")
    assert res.status_code == 200
    items = res.json()
    assert len(items) == 2
    assert {"risk_level", "probability", "recommendation", "timestamp"} <= items[0].keys()


def test_stats_uses_aggregation_and_counts_correctly(client, sample_payload):
    for age in (20, 35, 55, 70):
        client.post("/predict", json={**sample_payload, "age": age})

    res = client.get("/stats")
    assert res.status_code == 200
    s = res.json()
    assert s["total_predictions"] == 4
    bucket_sum = (
        s["high_risk_count"] + s["medium_risk_count"] + s["low_risk_count"]
    )
    assert bucket_sum == 4
    assert s["average_probability"] is not None
    assert 0.0 <= s["average_probability"] <= 1.0
