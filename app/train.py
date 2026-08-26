"""Train the model and freeze the drift reference.

Produces two artifacts in ``artifacts/``:
- model.joblib      : fitted HistGradientBoostingClassifier
- reference.json    : per-feature quantile bin edges + expected proportions,
                      predicted-score bins, and training metadata.

The reference is frozen *at training time* on the training split — the drift
monitor compares live traffic against what the model actually learned from,
not against whatever last week's traffic looked like.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import FEATURES, make_credit_data
from .drift import bin_proportions, quantile_edges

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def train(n: int = 40_000, seed: int = 7, artifact_dir: Path = ARTIFACT_DIR) -> dict:
    X, y = make_credit_data(n, stress=0.0, seed=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_depth=None,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - t0

    scores_te = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, scores_te)
    brier = brier_score_loss(y_te, scores_te)

    # Freeze drift reference on the training split.
    feature_edges, feature_expected = {}, {}
    for i, name in enumerate(FEATURES):
        edges = quantile_edges(X_tr[:, i])
        feature_edges[name] = edges.tolist()
        feature_expected[name] = bin_proportions(X_tr[:, i], edges).tolist()

    scores_tr = model.predict_proba(X_tr)[:, 1]
    score_edges = quantile_edges(scores_tr)
    score_expected = bin_proportions(scores_tr, score_edges).tolist()

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / "model.joblib")
    reference = {
        "model_version": "1.0.0",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_train": int(len(X_tr)),
        "test_auc": round(float(auc), 4),
        "test_brier": round(float(brier), 4),
        "fit_seconds": round(fit_seconds, 2),
        "feature_names": FEATURES,
        "feature_edges": feature_edges,
        "feature_expected": feature_expected,
        "score_edges": score_edges.tolist(),
        "score_expected": score_expected,
    }
    (artifact_dir / "reference.json").write_text(json.dumps(reference, indent=2))
    return reference


if __name__ == "__main__":
    ref = train()
    print(
        f"trained in {ref['fit_seconds']}s | "
        f"test AUC {ref['test_auc']} | Brier {ref['test_brier']}"
    )
    print(f"artifacts -> {ARTIFACT_DIR}")
