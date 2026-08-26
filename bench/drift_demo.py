"""End-to-end drift demo against a running server.

Phase 1 sends traffic drawn from the training distribution; phase 2 sends
macro-stress traffic (incomes down, utilization/delinquencies up). After each
phase it scrapes /metrics and prints the PSI the server computed for itself.

Usage:
    python -m bench.drift_demo --url http://localhost:8000 --rows 2000
"""

from __future__ import annotations

import argparse
import re

import httpx
import numpy as np

from app.data import FEATURES, make_credit_data

PSI_RE = re.compile(r'model_server_feature_psi\{feature="([^"]+)"\} ([0-9.eE+-]+)')
PRED_RE = re.compile(r"^model_server_prediction_psi ([0-9.eE+-]+)", re.M)


def send_traffic(client: httpx.Client, stress: float, rows: int, seed: int) -> None:
    X, _ = make_credit_data(rows, stress=stress, seed=seed)
    for start in range(0, rows, 64):
        chunk = X[start : start + 64]
        payload = {"rows": [dict(zip(FEATURES, map(float, r))) for r in chunk]}
        httpx_resp = client.post("/predict", json=payload)
        httpx_resp.raise_for_status()


def scrape_psi(client: httpx.Client) -> tuple[dict[str, float], float | None]:
    text = client.get("/metrics").text
    feats = {m.group(1): float(m.group(2)) for m in PSI_RE.finditer(text)}
    pred = PRED_RE.search(text)
    return feats, float(pred.group(1)) if pred else None


def label(v: float) -> str:
    return "MAJOR" if v > 0.25 else ("moderate" if v > 0.10 else "stable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--rows", type=int, default=2000)
    args = ap.parse_args()

    with httpx.Client(base_url=args.url, timeout=30.0) as client:
        print(f"phase 1: {args.rows} rows of baseline traffic (stress=0.0)")
        send_traffic(client, stress=0.0, rows=args.rows, seed=11)
        base, base_pred = scrape_psi(client)

        print(f"phase 2: {args.rows} rows of macro-stress traffic (stress=1.0)\n")
        send_traffic(client, stress=1.0, rows=args.rows, seed=12)
        stressed, stress_pred = scrape_psi(client)

    print(f"{'feature':<20} {'baseline PSI':>13} {'stressed PSI':>13}  verdict")
    print("-" * 58)
    for name in FEATURES:
        b, s = base.get(name, np.nan), stressed.get(name, np.nan)
        print(f"{name:<20} {b:>13.4f} {s:>13.4f}  {label(s)}")
    if base_pred is not None and stress_pred is not None:
        print(f"{'prediction_score':<20} {base_pred:>13.4f} {stress_pred:>13.4f}  {label(stress_pred)}")


if __name__ == "__main__":
    main()
