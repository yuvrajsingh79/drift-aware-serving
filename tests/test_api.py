from __future__ import annotations

from tests.conftest import VALID_ROW


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"ready": True}


def test_predict_returns_bounded_scores(client):
    resp = client.post("/predict", json={"rows": [VALID_ROW] * 4})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["scores"]) == 4
    assert all(0.0 <= s <= 1.0 for s in body["scores"])
    assert body["model_version"] == "1.0.0"


def test_predict_rejects_out_of_range_features(client):
    bad = dict(VALID_ROW, utilization=1.7)
    resp = client.post("/predict", json={"rows": [bad]})
    assert resp.status_code == 422


def test_predict_rejects_oversized_batch(client):
    resp = client.post("/predict", json={"rows": [VALID_ROW] * 257})
    assert resp.status_code == 422


def test_metrics_exposes_expected_series(client):
    client.post("/predict", json={"rows": [VALID_ROW]})
    text = client.get("/metrics").text
    for series in (
        'model_server_predict_requests_total{status="ok"} 1.0',
        "model_server_predict_latency_seconds_bucket",
        "model_server_drift_window_size 1.0",
        'model_server_model_info{model_version="1.0.0"',
    ):
        assert series in text, f"missing series: {series}"


def test_feature_psi_appears_once_window_is_warm(client):
    for _ in range(3):
        client.post("/predict", json={"rows": [VALID_ROW] * 100})
    text = client.get("/metrics").text
    assert 'model_server_feature_psi{feature="income"}' in text
    assert "model_server_prediction_psi" in text
