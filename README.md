# apparel-forecast

Open-source benchmark and toolkit for **apparel demand forecasting**.
Code only: **no pretrained weights are distributed.** You bring the data
(public research datasets, or your own POS export), and train locally.

Roadmap: demand forecasting → inventory optimisation (sales vs. stock) →
markdown / campaign timing. v0.1 covers the orthodox forecasting benchmark.

## Why code-only

The best public apparel datasets (e.g. VISUELLE 2.0, H&M Kaggle) are
distributed under research / non-commercial terms. Whether trained weights are
a derivative of the data is legally unsettled, so we publish code, the
reproduction recipe and scores — never weights.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python scripts/run_benchmark.py --data synthetic            # ~25 s
python scripts/run_benchmark.py --data csv --products products.csv --sales sales.csv
```

## Data

All sources are converted to one canonical schema (`src/apparel_forecast/data/schema.py`):
`products` (attributes, season, launch price) and `sales` (product × week since
release: sales, stock, price, discount, stockout flag).

| Source | Status | Notes |
|---|---|---|
| Synthetic generator | ✅ | lifecycle curves, hit/flop noise, season effects, markdowns with elasticity, stock-censored sales; also returns the true demand |
| CSV (own data) | ✅ | anything in the canonical schema |
| VISUELLE 2.0 | ⏳ adapter planned | request via the authors' form; check its terms |

## Tasks

| Task | Input | Predict | Business use |
|---|---|---|---|
| `new_product` | attributes only | weeks 1–12 | initial buy |
| `so_fore` | attributes + weeks 1–2 sales | weeks 3–12 | replenishment / markdown |

Backtests split **by season** (train on all earlier seasons, test on the last
two). Random product splits leak season effects and are not used.

Metrics: WAPE (weekly), WAPE_total (per-product 12-week total, i.e. order
quantity), Bias (+ = over-buy), pinball loss and 80% interval coverage for
quantile models. On synthetic data we also score against the *true*
uncensored demand.

## Baseline results (synthetic, 800 products/season, mean ± sd over 3 seeds)

| task | model | WAPE | WAPE_total | Bias | WAPE vs demand | Bias vs demand |
|---|---|---|---|---|---|---|
| new_product | global_curve | 0.866 | 0.678 | −0.05 | 0.789 | −0.26 |
| new_product | category_curve | 0.781 | 0.579 | −0.06 | 0.717 | −0.26 |
| new_product | knn_attributes | 0.776 | 0.562 | −0.05 | 0.713 | −0.26 |
| new_product | lgbm_tweedie | **0.747** | **0.545** | −0.12 | **0.702** | −0.31 |
| so_fore | naive_last | 0.811 | 0.611 | −0.39 | 0.736 | −0.53 |
| so_fore | category_curve | 0.728 | 0.495 | +0.01 | 0.668 | −0.23 |
| so_fore | knn_attributes | 0.748 | 0.516 | +0.02 | 0.683 | −0.22 |
| so_fore | lgbm_tweedie | **0.676** | **0.445** | −0.09 | **0.644** | −0.31 |

`lgbm_quantile` (p50) has a lower weekly WAPE but a large negative bias
(median < mean for skewed sales); use it for p10/p90 bands, not as the point
forecast. Its 80% interval covers ~74% (slightly under-dispersed).

Take-aways:
* 2 weeks of observed sales cut order-quantity error (WAPE_total) by ~18%.
* Every model is ~25% biased low against true demand: training on censored
  sales teaches models that stockouts are low demand. Fixing this is the
  bridge to inventory optimisation (next milestone).

## Adding a model

Subclass `models.base.Forecaster`, implement `fit(products, sales, task)` and
`predict(products, observed, task)` returning `product_id, week, yhat`
(optionally `q10/q50/q90`), and add it to `MODELS` in `scripts/run_benchmark.py`.

## License

Apache-2.0 (code). Datasets keep their own licenses.
