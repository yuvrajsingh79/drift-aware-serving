<h1 align="center">drift-aware-serving</h1>

<p align="center">
  <em>A FastAPI model server that monitors its own input distribution &mdash; PSI drift detection computed at Prometheus scrape time, with no sidecar and no batch job.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/tests-14%20passing-2ea043" alt="14 tests passing">
  <img src="https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Prometheus-scrape--time%20PSI-E6522C?logo=prometheus&logoColor=white" alt="Prometheus scrape-time PSI">
  <img src="https://img.shields.io/badge/held--out%20AUC-0.858-8b5cf6" alt="Held-out AUC 0.858">
  <img src="https://img.shields.io/badge/license-MIT-3fb950" alt="MIT license">
</p>

---

A FastAPI model server that treats observability as part of the model, not an
afterthought: Prometheus metrics, latency SLO histograms, and **sliding-window
PSI drift detection computed at scrape time** — no sidecar, no batch job, no
extra service.

![Sliding-window PSI drift detection](assets/drift-psi-monitoring.gif)

## The problem

Most model servers ship with `/predict` and a health check. Then the input
distribution moves — an upstream schema change, a macro shift, a broken
feature pipeline — and the first "alert" is a business metric three weeks
later. Drift detection usually gets bolted on as a separate batch job that
compares yesterday's traffic to training data, which means the signal arrives
hours-to-days late and lives in a different system than your latency and
error-rate alerts.

This repo takes a different position: **the server already sees every request,
so let it monitor its own inputs.** Drift becomes just another Prometheus
series, alerted on with the same rules engine as p99 latency.

## Architecture

```
                       ┌──────────────────────────────────────────────┐
                       │              FastAPI app (factory)           │
 POST /predict ──────► │  pydantic validation ─► sklearn model        │
                       │        │                    │                │
                       │        ▼                    ▼                │
                       │  DriftMonitor window   score histogram       │
                       │  (deque, maxlen=2000)                        │
                       │        │                                     │
 GET /metrics ───────► │  DriftCollector.collect()  ◄── PSI computed  │
      ▲                │  + Counter/Histogram/Gauge     lazily here   │
      │                └──────────────────────────────────────────────┘
 Prometheus scrape (15s) ──► alert rules: PSI > 0.25 (15m) → page
```

Key decisions, and why:

- **PSI over KS tests.** At serving volume, significance tests degenerate:
  with 10k+ samples per window a KS test flags shifts that are statistically
  real but practically irrelevant — the p-value mostly measures your traffic.
  PSI is an effect-size metric with volume-independent thresholds
  (< 0.10 stable, 0.10–0.25 moderate, > 0.25 major) that credit-risk teams
  have used for decades.
- **Quantile bins frozen at training time.** Bin edges come from training-set
  deciles, not equal-width bins — equal-width binning piles skewed features
  (income) into two bins and blinds PSI exactly where you need it. The
  reference lives in `artifacts/reference.json`, versioned with the model.
- **PSI computed at scrape time** via a Prometheus custom collector. Pull
  model means drift math runs exactly as often as you scrape. With a 2,000-row
  window × 8 features it's sub-millisecond per scrape.
- **`def`, not `async def`, for `/predict`.** sklearn inference is sync and
  CPU-bound; declaring the route `def` makes FastAPI run it on the threadpool
  instead of blocking the event loop.
- **Per-app `CollectorRegistry`** (app factory pattern) so tests never hit
  "duplicated timeseries" errors and metrics never bleed across instances.
- **Prediction drift too.** Feature PSI catches covariate shift; the
  predicted-score PSI catches the compound effect — in the demo below it's
  the loudest signal of all.

## Results (measured in this repo, 2 vCPU container, Python 3.12)

### Drift demo — `python -m bench.drift_demo`

2,000 rows of baseline traffic, then 2,000 rows of "macro stress" traffic
(incomes contract ~36%, utilization and delinquencies rise). PSI as computed
by the live server, scraped from `/metrics`:

| feature            | baseline PSI | stressed PSI | verdict  |
|--------------------|-------------:|-------------:|----------|
| income             | 0.0035       | 0.7988       | MAJOR    |
| debt_to_income     | 0.0023       | 0.2540       | MAJOR    |
| utilization        | 0.0038       | 1.8042       | MAJOR    |
| age                | 0.0051       | 0.0043       | stable   |
| tenure_months      | 0.0058       | 0.0026       | stable   |
| num_delinquencies  | 0.0000       | 0.8132       | MAJOR    |
| credit_lines       | 0.0065       | 0.0048       | stable   |
| recent_inquiries   | 0.0007       | 0.9235       | MAJOR    |
| prediction_score   | 0.0045       | **3.5099**   | MAJOR    |

Two things worth noticing: the monitor is *selective* (un-shifted features
stay at PSI ≈ 0.005 even while others blow past 0.25 — low false-positive
surface), and prediction-score PSI (3.51) amplifies the compound feature
shift, because the model's nonlinear interactions concentrate the change.

### Latency — `python -m bench.loadtest` (1 uvicorn worker)

| conc | batch | p50 ms | p95 ms | p99 ms | req/s | rows/s |
|-----:|------:|-------:|-------:|-------:|------:|-------:|
| 1    | 1     | 3.30   | 7.46   | 16.56  | 244   | 244    |
| 8    | 1     | 53.1   | 70.7   | 84.0   | 153   | 153    |
| 32   | 1     | 193    | 270    | 292    | 164   | 164    |
| 8    | 32    | 52.6   | 70.1   | 77.7   | 153   | **4,899** |

The honest reading: single-row throughput does **not** scale with concurrency
on one worker — the GIL and threadpool contention flatten it (~150–240 req/s
regardless), and added concurrency only buys queueing latency (p50 3 ms → 193 ms).
Batching is the lever that matters: at the same concurrency, batch=32 moves
~32× the rows at identical p95. If your clients can't batch, scale workers
(`--workers N`) or replicas — not client concurrency.

Model: `HistGradientBoostingClassifier`, held-out AUC 0.858, Brier 0.150
(synthetic credit-risk task; see `app/data.py` for the explicit generative
process — drift is *injectable*, which is what makes the monitor testable).

## Quickstart

```bash
pip install -r requirements.txt
python -m app.train                 # writes artifacts/model.joblib + reference.json
uvicorn app.main:app --port 8000

# in another shell
curl -s localhost:8000/metrics | grep feature_psi
python -m bench.loadtest --concurrency 1 8 32
python -m bench.drift_demo          # watch PSI cross the 0.25 threshold
pytest                              # 14 tests
```

Or with Prometheus wired up:

```bash
docker compose up --build           # server :8000, Prometheus :9090
```

Alert rules in `prometheus/alerts.yml`: feature/prediction PSI > 0.25 for
15 m pages, p99 > 250 ms for 10 m warns, error rate > 1% pages.

## Using your own model

1. Replace `app/train.py`'s model with yours; keep the two artifacts:
   `model.joblib` (anything with `predict_proba`) and `reference.json`
   (quantile edges + expected proportions per feature, from *training* data).
2. Update `FeatureRow` in `app/main.py` with your schema.
3. Everything else — metrics, drift collector, alerts — is model-agnostic.

## Limitations (deliberate scope)

- Per-replica windows: each pod computes PSI on its own traffic. Under a
  load balancer that's usually fine (traffic is i.i.d. across pods); if you
  need a global view, aggregate with `max by (feature)` in PromQL.
- PSI on numeric features only; categorical features need frequency-table
  PSI (same math, category bins) — straightforward extension.
- No label-drift / performance monitoring: that requires delayed ground
  truth and belongs in a different loop than request-time monitoring.

MIT © 2026 Yuvraj Singh
