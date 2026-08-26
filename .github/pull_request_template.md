## What changed

<!-- One or two sentences. -->

## Why

<!-- The problem this solves. -->

## Measurements

<!-- Required if you touched the PSI math, the generative process, or the
     training script (app/drift.py, app/data.py, app/train.py).
     Re-run `python -m bench.drift_demo` and paste the new table, plus the
     AUC/Brier line from `python -m app.train`.
     Delete this section if it does not apply. -->

## Checklist

- [ ] `pytest -q` passes
- [ ] The README results tables still match what the code actually produces
- [ ] `artifacts/` is not committed — it stays regenerable from `python -m app.train`
- [ ] New or changed metric names are reflected in `prometheus/alerts.yml`
