from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from app.data import FEATURES, make_credit_data


def test_model_discriminates_on_fresh_data(artifacts):
    model = joblib.load(artifacts / "model.joblib")
    X, y = make_credit_data(10_000, stress=0.0, seed=99)
    auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
    assert auc > 0.80


def test_reference_is_internally_consistent(artifacts):
    ref = json.loads((artifacts / "reference.json").read_text())
    assert ref["feature_names"] == FEATURES
    for name in FEATURES:
        expected = np.asarray(ref["feature_expected"][name])
        edges = np.asarray(ref["feature_edges"][name])
        assert abs(expected.sum() - 1.0) < 1e-9
        assert len(expected) == len(edges) + 1
        assert np.all(np.diff(edges) > 0)
    assert abs(sum(ref["score_expected"]) - 1.0) < 1e-9
