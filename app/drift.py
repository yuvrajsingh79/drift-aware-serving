"""Population Stability Index (PSI) drift detection over a sliding window.

Why PSI and not a KS test? At serving volumes, classical significance tests
stop being useful: with tens of thousands of samples per window, a KS test
flags statistically significant differences that are practically irrelevant —
the p-value measures sample size as much as it measures shift. PSI is an
effect-size measure: it quantifies *how much* the distribution moved, so its
thresholds stay meaningful regardless of traffic volume. The conventional
reading (from decades of credit-scoring practice):

    PSI < 0.10        no meaningful change
    0.10 – 0.25       moderate shift, investigate
    > 0.25            major shift, retrain/rollback conversation

Design notes:
- Bins are *quantile* bins computed on the training reference, not
  equal-width bins. Equal-width binning concentrates most mass in a few bins
  for skewed features (income), which blinds PSI exactly where you need it.
- PSI is computed lazily at Prometheus scrape time via a custom collector.
  With a bounded window (default 2,000 rows x 8 features) the cost per scrape
  is sub-millisecond — no background scheduler, no extra service.
- The window is a deque(maxlen=N): memory-bounded by construction, and
  appends are thread-safe under CPython for our use (single writer pattern
  per worker thread; scrapes read a snapshot).
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterable

import numpy as np
from prometheus_client.core import GaugeMetricFamily

N_BINS = 10
# Small floor so empty bins don't produce log(0); standard PSI practice.
EPS = 1e-4


def quantile_edges(values: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Interior bin edges from reference-data quantiles (outer edges are ±inf)."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(values, qs))
    return edges


def bin_proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Proportion of values in each bin defined by interior edges."""
    idx = np.searchsorted(edges, values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / max(counts.sum(), 1.0)


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    """PSI = sum over bins of (a - e) * ln(a / e), with zero-proportion flooring."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e = e / e.sum()
    a = a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    """Sliding-window PSI monitor for feature and prediction-score drift."""

    def __init__(
        self,
        feature_names: list[str],
        feature_edges: dict[str, list[float]],
        feature_expected: dict[str, list[float]],
        score_edges: list[float],
        score_expected: list[float],
        window: int = 2000,
        min_samples: int = 200,
    ):
        self.feature_names = feature_names
        self.feature_edges = {k: np.asarray(v) for k, v in feature_edges.items()}
        self.feature_expected = {k: np.asarray(v) for k, v in feature_expected.items()}
        self.score_edges = np.asarray(score_edges)
        self.score_expected = np.asarray(score_expected)
        self.min_samples = min_samples
        self._rows: deque[np.ndarray] = deque(maxlen=window)
        self._scores: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()

    def observe(self, rows: np.ndarray, scores: Iterable[float]) -> None:
        with self._lock:
            for row in rows:
                self._rows.append(row)
            for s in scores:
                self._scores.append(float(s))

    def snapshot(self) -> dict:
        """Current PSI per feature + prediction-score PSI. Returns {} if the
        window is too small for stable estimates."""
        with self._lock:
            rows = np.asarray(self._rows)
            scores = np.asarray(self._scores)
        if len(rows) < self.min_samples:
            return {"window_size": int(len(rows)), "features": {}, "prediction": None}
        out: dict[str, float] = {}
        for i, name in enumerate(self.feature_names):
            actual = bin_proportions(rows[:, i], self.feature_edges[name])
            out[name] = psi(self.feature_expected[name], actual)
        pred_actual = bin_proportions(scores, self.score_edges)
        return {
            "window_size": int(len(rows)),
            "features": out,
            "prediction": psi(self.score_expected, pred_actual),
        }


class DriftCollector:
    """Prometheus custom collector: PSI is computed at scrape time (pull
    model), so drift math runs exactly as often as your scrape interval."""

    def __init__(self, monitor: DriftMonitor):
        self._monitor = monitor

    def collect(self):
        snap = self._monitor.snapshot()
        window = GaugeMetricFamily(
            "model_server_drift_window_size",
            "Rows currently in the drift sliding window",
        )
        window.add_metric([], snap["window_size"])
        yield window

        g = GaugeMetricFamily(
            "model_server_feature_psi",
            "PSI of live feature distribution vs training reference "
            "(<0.1 stable, 0.1-0.25 moderate, >0.25 major)",
            labels=["feature"],
        )
        for name, value in snap["features"].items():
            g.add_metric([name], value)
        yield g

        if snap["prediction"] is not None:
            p = GaugeMetricFamily(
                "model_server_prediction_psi",
                "PSI of predicted-score distribution vs training reference",
            )
            p.add_metric([], snap["prediction"])
            yield p
