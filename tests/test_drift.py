from __future__ import annotations

import numpy as np

from app.data import FEATURES, make_credit_data
from app.drift import DriftMonitor, bin_proportions, psi, quantile_edges


def _reference(X: np.ndarray):
    edges = {n: quantile_edges(X[:, i]) for i, n in enumerate(FEATURES)}
    expected = {n: bin_proportions(X[:, i], edges[n]) for i, n in enumerate(FEATURES)}
    return edges, expected


def test_psi_identical_distribution_is_near_zero():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(10.8, 0.5, 20_000)
    live = rng.lognormal(10.8, 0.5, 5_000)
    edges = quantile_edges(ref)
    val = psi(bin_proportions(ref, edges), bin_proportions(live, edges))
    assert 0 <= val < 0.02


def test_psi_detects_severe_shift():
    rng = np.random.default_rng(1)
    ref = rng.lognormal(10.8, 0.5, 20_000)
    live = rng.lognormal(10.3, 0.5, 5_000)  # ~40% income contraction
    edges = quantile_edges(ref)
    val = psi(bin_proportions(ref, edges), bin_proportions(live, edges))
    assert val > 0.25


def test_psi_handles_empty_bins_without_inf():
    expected = np.array([0.5, 0.5, 0.0])
    actual = np.array([0.0, 0.0, 1.0])
    val = psi(expected, actual)
    assert np.isfinite(val) and val > 0


def test_quantile_edges_monotonic_and_bounded():
    rng = np.random.default_rng(2)
    edges = quantile_edges(rng.exponential(48, 10_000))
    assert np.all(np.diff(edges) > 0)
    assert len(edges) <= 9  # 10 bins -> at most 9 interior edges


def test_monitor_end_to_end_flags_stress_traffic():
    X_ref, _ = make_credit_data(20_000, stress=0.0, seed=3)
    edges, expected = _reference(X_ref)
    monitor = DriftMonitor(
        feature_names=FEATURES,
        feature_edges={k: v.tolist() for k, v in edges.items()},
        feature_expected={k: v.tolist() for k, v in expected.items()},
        score_edges=np.linspace(0.1, 0.9, 9).tolist(),
        score_expected=(np.ones(10) / 10).tolist(),
        window=2000,
    )
    # Baseline traffic: nothing should exceed the moderate threshold.
    X_live, _ = make_credit_data(2000, stress=0.0, seed=4)
    monitor.observe(X_live, np.full(2000, 0.5))
    baseline = monitor.snapshot()["features"]
    assert max(baseline.values()) < 0.1

    # Stress traffic: shifted features must cross the major threshold.
    X_stress, _ = make_credit_data(2000, stress=1.0, seed=5)
    monitor.observe(X_stress, np.full(2000, 0.5))
    stressed = monitor.snapshot()["features"]
    assert stressed["income"] > 0.25
    assert stressed["utilization"] > 0.25
    # Un-shifted features stay quiet even under stress.
    assert stressed["credit_lines"] < 0.1


def test_monitor_below_min_samples_reports_empty():
    monitor = DriftMonitor(
        feature_names=["f"],
        feature_edges={"f": [0.5]},
        feature_expected={"f": [0.5, 0.5]},
        score_edges=[0.5],
        score_expected=[0.5, 0.5],
        window=100,
        min_samples=50,
    )
    monitor.observe(np.zeros((10, 1)), np.zeros(10))
    snap = monitor.snapshot()
    assert snap["features"] == {} and snap["prediction"] is None
