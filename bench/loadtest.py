"""Async load test for /predict: p50/p95/p99 latency and throughput.

Usage:
    python -m bench.loadtest --url http://localhost:8000 \
        --concurrency 1 8 32 --requests 500 --batch 1

Latency is measured client-side per request (full round trip). The server's
own view lives in model_server_predict_latency_seconds — comparing the two
tells you how much time is queueing vs handler work.
"""

from __future__ import annotations

import argparse
import asyncio
import time

import httpx
import numpy as np

from app.data import FEATURES, make_credit_data


def sample_payload(rng: np.random.Generator, batch: int) -> dict:
    X, _ = make_credit_data(batch, stress=0.0, seed=int(rng.integers(1 << 31)))
    rows = [dict(zip(FEATURES, map(float, row))) for row in X]
    return {"rows": rows}


async def run_level(url: str, concurrency: int, total: int, batch: int) -> dict:
    rng = np.random.default_rng(42)
    payloads = [sample_payload(rng, batch) for _ in range(min(total, 200))]
    latencies: list[float] = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(base_url=url, timeout=30.0) as client:
        # Warmup outside the measurement window.
        for _ in range(20):
            await client.post("/predict", json=payloads[0])

        async def one(i: int) -> None:
            async with sem:
                t0 = time.perf_counter()
                r = await client.post("/predict", json=payloads[i % len(payloads)])
                r.raise_for_status()
                latencies.append(time.perf_counter() - t0)

        t_start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total)))
        wall = time.perf_counter() - t_start

    lat = np.asarray(latencies) * 1000  # ms
    return {
        "concurrency": concurrency,
        "requests": total,
        "batch": batch,
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2),
        "rps": round(total / wall, 1),
        "rows_per_s": round(total * batch / wall, 1),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    header = f"{'conc':>5} {'batch':>6} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'req/s':>8} {'rows/s':>9}"
    print(header)
    print("-" * len(header))
    for c in args.concurrency:
        r = await run_level(args.url, c, args.requests, args.batch)
        print(
            f"{r['concurrency']:>5} {r['batch']:>6} {r['p50_ms']:>8} "
            f"{r['p95_ms']:>8} {r['p99_ms']:>8} {r['rps']:>8} {r['rows_per_s']:>9}"
        )


if __name__ == "__main__":
    asyncio.run(main())
