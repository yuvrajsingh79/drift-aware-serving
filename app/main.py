"""FastAPI model server with first-class observability.

Endpoints:
    POST /predict   batch scoring (1-256 rows)
    GET  /metrics   Prometheus exposition
    GET  /health    liveness
    GET  /ready     readiness (model loaded)

Everything is wired through an app factory with a per-app CollectorRegistry.
That one decision keeps tests honest: each TestClient gets a fresh registry,
so there are no duplicated-timeseries errors and no cross-test metric bleed.
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from .data import FEATURES
from .drift import DriftCollector, DriftMonitor

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"

# Latency SLO buckets: dense in the 1-100 ms range where a tabular model
# server actually lives; sparse tail so p99 blowups are still visible.
LATENCY_BUCKETS = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
)


class FeatureRow(BaseModel):
    income: float = Field(gt=0)
    debt_to_income: float = Field(ge=0, le=1)
    utilization: float = Field(ge=0, le=1)
    age: float = Field(ge=18, le=100)
    tenure_months: float = Field(ge=0)
    num_delinquencies: float = Field(ge=0)
    credit_lines: float = Field(ge=0)
    recent_inquiries: float = Field(ge=0)

    def as_array(self) -> list[float]:
        return [getattr(self, name) for name in FEATURES]


class PredictRequest(BaseModel):
    rows: list[FeatureRow] = Field(min_length=1, max_length=256)


class PredictResponse(BaseModel):
    scores: list[float]
    model_version: str


def create_app(artifact_dir: Path = ARTIFACT_DIR, drift_window: int = 2000) -> FastAPI:
    registry = CollectorRegistry()

    requests_total = Counter(
        "model_server_predict_requests_total",
        "Prediction requests by outcome",
        ["status"],
        registry=registry,
    )
    latency = Histogram(
        "model_server_predict_latency_seconds",
        "End-to-end /predict handler latency",
        buckets=LATENCY_BUCKETS,
        registry=registry,
    )
    batch_size = Histogram(
        "model_server_predict_batch_size",
        "Rows per prediction request",
        buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256),
        registry=registry,
    )
    score_hist = Histogram(
        "model_server_prediction_score",
        "Distribution of emitted scores",
        buckets=tuple(np.round(np.arange(0.1, 1.0, 0.1), 1)),
        registry=registry,
    )
    inflight = Gauge(
        "model_server_inflight_requests",
        "Concurrent /predict requests",
        registry=registry,
    )
    model_info = Gauge(
        "model_server_model_info",
        "Static model metadata (value is always 1)",
        ["model_version", "trained_at"],
        registry=registry,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ref = json.loads((artifact_dir / "reference.json").read_text())
        app.state.model = joblib.load(artifact_dir / "model.joblib")
        app.state.reference = ref
        app.state.monitor = DriftMonitor(
            feature_names=ref["feature_names"],
            feature_edges=ref["feature_edges"],
            feature_expected=ref["feature_expected"],
            score_edges=ref["score_edges"],
            score_expected=ref["score_expected"],
            window=drift_window,
        )
        registry.register(DriftCollector(app.state.monitor))
        model_info.labels(
            model_version=ref["model_version"], trained_at=ref["trained_at"]
        ).set(1)
        app.state.ready = True
        yield

    app = FastAPI(title="drift-aware-serving", version="1.0.0", lifespan=lifespan)

    # `def` (not `async def`) is deliberate: sklearn inference is sync and
    # CPU-bound, so FastAPI runs it on the threadpool instead of blocking the
    # event loop. With async def, one slow batch would stall every request.
    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        t0 = time.perf_counter()
        inflight.inc()
        try:
            X = np.asarray([row.as_array() for row in req.rows])
            scores = request.app.state.model.predict_proba(X)[:, 1]
            request.app.state.monitor.observe(X, scores)
            for s in scores:
                score_hist.observe(float(s))
            batch_size.observe(len(req.rows))
            requests_total.labels(status="ok").inc()
            return PredictResponse(
                scores=[round(float(s), 6) for s in scores],
                model_version=request.app.state.reference["model_version"],
            )
        except Exception:
            requests_total.labels(status="error").inc()
            raise
        finally:
            inflight.dec()
            latency.observe(time.perf_counter() - t0)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> dict:
        return {"ready": bool(getattr(request.app.state, "ready", False))}

    return app


app = create_app()
