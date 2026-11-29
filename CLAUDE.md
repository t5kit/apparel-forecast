# apparel-forecast

Open-source apparel demand forecasting toolkit. Roadmap:
demand forecasting -> inventory optimisation (sales vs. stock) -> markdown / campaign timing.

## Non-negotiable policies

- **Code only. Never publish or commit trained weights.** Do not add code that saves
  models to disk by default. Scores and reproduction scripts are what we publish.
- **Never commit data.** Research datasets (VISUELLE 2.0, H&M Kaggle, ...) have
  research / non-commercial terms. Real data lives in `data/` (gitignored) and stays local.
  Do not copy real-data rows into tests, docs, notebooks or issues — use the synthetic generator.
- **This repository is public. Never write secrets or private information into it** —
  passwords, API keys, tokens, personal names / emails / contact details, local absolute
  paths, internal company data. This covers code, CLAUDE.md, docs, notebooks, tests,
  commit messages and issues. Credentials go in environment variables or `.env`
  (gitignored), and commits use a no-reply email.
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
  Exception (decided 2026-11-28): `n_shops` (number of stores a product is allocated to)
  is treated as a pre-launch planned attribute, since the allocation plan exists before launch.
  It must come from a real allocation plan. VISUELLE 2.0 has none: its shop count only covers
  shops that sold >= ~6 units and shops added after launch (corr 0.98 with total sales), so the
  adapter exposes it as `n_shops_observed`, which models must not use for test products.
- Ordering (decided 2026-11-29): assume **no in-season re-production** — one initial buy per
  product. `scripts/run_two_stage.py` (reorder after week 2) is kept only as a what-if.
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

## Current status (v0.2, 2026-11-29)

- VISUELLE 2.0 adapter (product / item-shop), DINOv2-small image features, date features.
  Best: `lgbm_image_tweedie_date` (new product WAPE 0.758, so_fore 0.351). See README for scores.
  Item-shop new product: 0.814 vs paper 0.890 (same dataset; 1 seed, `run_visuelle2_itemshop.py --tasks new_product`).
- Initial buy: `ordering.py` (newsvendor, profit / lost / leftover), `models/total_quantile.py`.
- Stockout correction: `censoring.py` + `models.Unconstrained` (`--unconstrain` in scripts).
- Known issues:
  - VISUELLE new-product forecasts ~30% low. Causes: shops per product grow across seasons
    (per-shop sales flat) and out-of-sample shrinkage of skewed sales. Not stockouts
    (0.6% of item-shop weeks). The user rejected rescaling forecasts by a multiplier;
    handle bias through quantile orders or real inputs (allocation plan), not constants.
  - Raw 80% intervals cover ~70%; `Recalibrated` (past-season level remapping) brings them to ~0.81.
  - Synthetic: still ~−0.2 bias vs true demand after stockout correction.

## Next steps

1. Markdown timing optimisation.
2. Optional: item-shop results over 3 seeds; Google Trends / shop features; series grouping.

## Style

- Python >= 3.10, type hints, small functions, pandas long format (`product_id, week, ...`).
- Add/extend tests in `tests/` for every new adapter, model, or metric.
- Discussion with the user is in Japanese; code, comments and docs in English.
