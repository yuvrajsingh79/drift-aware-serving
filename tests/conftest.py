from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import create_app  # noqa: E402
from app.train import ARTIFACT_DIR, train  # noqa: E402


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory) -> Path:
    """Train once per test session. Reuses repo artifacts if present so the
    suite stays fast after `python -m app.train` has been run."""
    if (ARTIFACT_DIR / "model.joblib").exists():
        return ARTIFACT_DIR
    target = tmp_path_factory.mktemp("artifacts")
    train(n=12_000, artifact_dir=target)
    return target


@pytest.fixture()
def client(artifacts: Path):
    app = create_app(artifact_dir=artifacts, drift_window=500)
    with TestClient(app) as c:
        yield c


VALID_ROW = {
    "income": 52_000.0,
    "debt_to_income": 0.21,
    "utilization": 0.35,
    "age": 41,
    "tenure_months": 60,
    "num_delinquencies": 0,
    "credit_lines": 6,
    "recent_inquiries": 1,
}
