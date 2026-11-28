# apparel-forecast

Open-source apparel demand forecasting toolkit. Roadmap:
demand forecasting -> inventory optimisation (sales vs. stock) -> markdown / campaign timing.

## Non-negotiable policies

- **Code only. Never publish or commit trained weights.** Do not add code that saves
  models to disk by default. Scores and reproduction scripts are what we publish.
- **Never commit data.** Research datasets (VISUELLE 2.0, H&M Kaggle, ...) have
  research / non-commercial terms. Real data lives in `data/` (gitignored) and stays local.
  Do not copy real-data rows into tests, docs, notebooks or issues — use the synthetic generator.
- Code license: Apache-2.0. New dependencies must have a permissive license
  (MIT / BSD / Apache). Check before adding.

## Architecture

- `src/apparel_forecast/data/schema.py` — canonical schema (`products`, `sales`).
  Every source gets an **adapter** that converts to this schema; core code never
  depends on a specific dataset.
- `data/synthetic.py` — synthetic generator. Also returns true (uncensored) demand,
  which real data never has; use it to measure censoring effects.
- `tasks.py` — `new_product` (n_obs=0) and `so_fore` (n_obs=2), horizon 12 weeks.
- `models/` — all models implement `Forecaster.fit(products, sales, task)` and
  `predict(products, observed, task)` -> `product_id, week, yhat [, q10, q50, q90]`.
- `backtest.py` / `metrics.py` — evaluation. `scripts/run_benchmark.py` — entry point.

## Evaluation rules

- Split **by season only** (train on strictly earlier seasons). Never random product splits.
- At predict time a model may see only test-product attributes and weeks 1..n_obs.
  Future discounts/prices are NOT inputs unless explicitly added as a "planned" scenario.
- Headline metric: WAPE. Always also report WAPE_total (order quantity) and Bias.
  Quantile models: pinball loss and 80% coverage. Median (q50) is not the point forecast.
- Report mean ± sd over >= 3 seeds on synthetic data before claiming an improvement.
- Any new model must be compared against `category_curve` and `knn_attributes`.

## Commands

```bash
pip install -e ".[dev]"
pytest -q                                   # must pass before every commit
python scripts/run_benchmark.py --data synthetic --seed 0
```

## Current status (v0.1)

- Baselines + LightGBM (tweedie / quantile) on synthetic data. See README for scores.
- Known issue: all models ~25% biased low vs true demand (trained on stock-censored sales).

## Next steps

1. VISUELLE 2.0 adapter (`data/visuelle2.py`) — data obtained by the user via the authors' form.
2. Censoring-aware training (stockout weeks as lower bounds / demand unconstraining).
3. Newsvendor-style order quantity from quantile forecasts; evaluate with profit/lost-sales/leftover.
4. Markdown timing optimisation.

## Style

- Python >= 3.10, type hints, small functions, pandas long format (`product_id, week, ...`).
- Add/extend tests in `tests/` for every new adapter, model, or metric.
- Discussion with the user is in Japanese; code, comments and docs in English.
