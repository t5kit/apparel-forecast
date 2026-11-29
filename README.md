# apparel-forecast

Open-source benchmark and toolkit for **apparel demand forecasting**.
Code only: **no pretrained weights are distributed.** You bring the data
(public research datasets, or your own POS export), and train locally.

Roadmap: demand forecasting → inventory optimisation (sales vs. stock) →
markdown / campaign timing. Forecasting, the initial-buy (newsvendor) step and
stockout correction are in place; markdown timing is next.

## Why code-only

The best public apparel datasets (e.g. VISUELLE 2.0, H&M Kaggle) are
distributed under research / non-commercial terms. Whether trained weights are
a derivative of the data is legally unsettled, so we publish code, the
reproduction recipe and scores — never weights.

## Quick start

```bash
pip install -e ".[dev]"            # add ".[image]" for image embeddings (torch, transformers, pillow)
pytest -q
python scripts/run_benchmark.py --data synthetic            # ~25 s
python scripts/run_benchmark.py --data csv --products products.csv --sales sales.csv   # format: "Your own data"
```

VISUELLE 2.0 (after obtaining it from the authors; keep it under `data/`, which is gitignored):

```bash
python -m apparel_forecast.data.visuelle2 data/visuelle2                 # print headers only
python scripts/embed_visuelle2_images.py --zip data/raw/visuelle2.zip    # DINOv2-small, ~2 GB RAM
E=data/visuelle2/image_emb_dinov2_small.npz
python scripts/run_benchmark.py --data visuelle2 --image-emb $E --model-seeds 0 1 2
python scripts/run_benchmark.py --data visuelle2 --image-emb $E --horizon 6 --tasks new_product
python scripts/run_visuelle2_itemshop.py --image-emb $E                  # item-shop level, ~1.8 GB RAM
python scripts/run_visuelle2_itemshop.py --image-emb $E --tasks new_product   # ~2.1 GB RAM
python scripts/run_ordering.py --data visuelle2 --image-emb $E --unconstrain
python scripts/run_ordering.py --data synthetic --seeds 0 1 2 --unconstrain
```

## Data

All sources are converted to one canonical schema (`src/apparel_forecast/data/schema.py`):
`products` (attributes, season, launch price) and `sales` (product × week since
release: sales, stock, price, discount, stockout flag).

| Source | Status | Notes |
|---|---|---|
| Synthetic generator | ✅ | lifecycle curves, hit/flop noise, season effects, markdowns with elasticity, stock-censored sales; also returns the true demand |
| CSV (own data) | ✅ | anything in the canonical schema |
| VISUELLE 2.0 | ✅ `data/visuelle2.py` | product or item-shop level; restocks and prices included. Request via the authors' form; research / non-commercial terms |

VISUELLE 2.0 notes:
* Its per-product shop count is **an outcome, not a plan** (a shop appears only
  after selling ~6 units, many shops are added after launch; correlation 0.98
  with total sales). The adapter exposes it as `n_shops_observed`, which models
  must not use for test products. A real allocation plan may be passed as `n_shops`.
* Image embeddings come from DINOv2-small (Apache-2.0 code and weights). The
  embedding table is derived from the data and stays in `data/`.

## Your own data

Export two CSV files (UTF-8, header row, comma-separated) and run:

```bash
python scripts/run_benchmark.py --data csv --products products.csv --sales sales.csv
```

**`products.csv`** — one row per product (style-colour):

| column | required | meaning | example |
|---|---|---|---|
| `product_id` | yes | unique id; written the same way in both files (read as text, so `0012` stays `0012`) | `A0012` |
| `category` | yes | product category | `dress` |
| `color` | yes | colour | `navy` |
| `fabric` | yes | main material | `cotton` |
| `season` | yes | season label; one `year` and `season_type` per label | `SS24` |
| `season_type` | yes | `SS` (spring/summer) or `AW` (autumn/winter) | `SS` |
| `year` | yes | season year | `2024` |
| `release_date` | yes | first selling day, `YYYY-MM-DD` | `2024-03-04` |
| `launch_price` | yes | list price at launch (any currency) | `59.0` |
| `n_shops` | no | planned number of stores from the **allocation plan made before launch**. Leave the column out if you only know it afterwards: an after-the-fact count leaks the outcome | `40` |

**`sales.csv`** — one row per product and week since release:

| column | required | meaning | example |
|---|---|---|---|
| `product_id` | yes | as in `products.csv` | `A0012` |
| `week` | yes | 1 = the first 7 days from `release_date`, 2 = the next 7, ... | `1` |
| `sales` | yes | units sold that week (no negatives: net returns out or clip to 0) | `37` |
| `stock` | yes, may be empty | units on hand at the start of the week | `120` |
| `price` | yes, may be empty | average selling price that week | `59.0` |
| `discount` | yes, may be empty | markdown vs `launch_price`, 0–1 (`0.3` = 30% off) | `0` |
| `stockout` | yes | `true`/`false` (or `1`/`0`): did it sell out that week? Write `false` if you do not track it | `false` |

```text
# products.csv
product_id,category,color,fabric,season,season_type,year,release_date,launch_price
A0012,dress,navy,cotton,SS24,SS,2024,2024-03-04,59.0

# sales.csv
product_id,week,sales,stock,price,discount,stockout
A0012,1,37,120,59.0,0,false
A0012,2,41,83,59.0,0,false
A0012,3,42,42,59.0,0,true
```

Notes:
* Include **at least 3 seasons** (2 to train on, 1 to test) and ideally ≥ 12 weeks
  per product. Weeks with zero sales should be rows with `sales` = 0; missing weeks
  are also treated as 0.
* The column names are fixed; rename yours to match. `load_csv` checks everything
  and lists each problem with a hint (e.g. a missing column, `stockout` = `maybe`,
  a `discount` of `30` instead of `0.3`, ids found only in `sales.csv`).
* In Python: `from apparel_forecast.data import load_csv; products, sales = load_csv("products.csv", "sales.csv")`.

## Reading the results

`run_benchmark.py` writes `results/summary.csv` (one row per task and model,
averaged over test seasons) and `results/folds.csv` (one row per test season).

| column | meaning | how to read it |
|---|---|---|
| `task` | `new_product`: forecast before launch. `so_fore`: after seeing weeks 1–2 | |
| `WAPE` | weekly error: sum of \|actual − forecast\| / sum of actual | lower is better; 0.80 = weekly errors add up to 80% of sales. Apparel new products are hard: 0.7–0.9 is typical |
| `WAPE_total` | same on each product's total over the horizon | the accuracy that matters for the initial buy |
| `Bias` | (sum forecast − sum actual) / sum actual | + over-forecast (over-buy), − under-forecast; −0.20 = 20% low |
| `MAE` | mean absolute weekly error in units | depends on your sales volume |
| `Pinball90`, `Cover80` | quantile models only: q90 loss, and the share of weeks inside the q10–q90 band | `Cover80` should be close to 0.80 |
| `…_vs_demand` | synthetic data only: scored against true (uncensored) demand | |
| `sec` | fit + predict time in seconds | |

How to judge a model: compare it with `category_curve` (category average curve)
and `knn_attributes` (average of similar past products) on **the same task**.
Those two are simple rules a planner could use by hand; a model is only worth
using if it beats both, ideally on `WAPE_total` without a large `Bias`.

`run_ordering.py` (synthetic / VISUELLE) scores initial buys instead:
`profit_ratio` (profit / profit with perfect foresight, 1 = best), `lost_share`
(demand not served), `leftover_share` (bought units left unsold) and
`order_vs_demand` (total bought vs total demand), per cost `scenario`.

## Tasks

| Task | Input | Predict | Business use |
|---|---|---|---|
| `new_product` | attributes (+ image, release date) | weeks 1–12 | initial buy |
| `so_fore` | the above + weeks 1–2 sales | weeks 3–12 | replenishment / markdown |

Backtests split **by season** (train on all earlier seasons, test on the last
two). Random product splits leak season effects and are not used.

Metrics: WAPE (weekly), WAPE_total (per-product total, i.e. order quantity),
Bias (+ = over-buy), pinball loss and 80% interval coverage for quantile
models. On synthetic data we also score against the *true* uncensored demand.

## Models

| Model | Idea |
|---|---|
| `global_curve`, `category_curve` | mean lifecycle curve (overall / per category) |
| `knn_attributes`, `knn_image` | mean curve of the k most similar past products (attributes / DINOv2 image) |
| `naive_last` | repeat the last observed week (so_fore only) |
| `lgbm_tweedie` | LightGBM, tweedie objective, one row per product × week; predicts the mean |
| `…_date` | + release month / week and calendar week of each target week (sales periods, holidays) |
| `lgbm_image_…` | + image-neighbour features (sales of visually similar *past* products, near-duplicate count, PCA) |
| `lgbm_quantile` | quantile bands; the point forecast is still the mean model (median is biased low) |
| `level_shape_*` | total level × lifecycle shape (category / gamma-like parameters / clustered patterns) |
| `…_unc` | any model trained on stockout-corrected demand (`models.Unconstrained`) |

## Results

### VISUELLE 2.0, product level, 12 weeks (season split, mean of 3 model seeds)

| task | model | WAPE | WAPE_total | Bias |
|---|---|---|---|---|
| new_product | category_curve | 0.868 | 0.826 | −0.15 |
| new_product | knn_attributes | 0.859 | 0.811 | −0.10 |
| new_product | lgbm_tweedie | 0.829 | 0.785 | −0.17 |
| new_product | lgbm_tweedie_date | 0.777 | 0.738 | −0.22 |
| new_product | lgbm_image_tweedie | 0.801 | 0.765 | −0.31 |
| new_product | **lgbm_image_tweedie_date** | **0.758** | **0.721** | −0.32 |
| so_fore | category_curve | 0.430 | 0.321 | +0.03 |
| so_fore | knn_attributes | 0.430 | 0.318 | +0.05 |
| so_fore | lgbm_tweedie | 0.382 | 0.263 | +0.06 |
| so_fore | lgbm_tweedie_date | 0.357 | 0.246 | +0.05 |
| so_fore | lgbm_image_tweedie | 0.369 | 0.248 | +0.01 |
| so_fore | **lgbm_image_tweedie_date** | **0.351** | **0.238** | +0.01 |

Best model vs `knn_attributes`: −12% WAPE (new product), −18% (so_fore).
Recency weighting of training seasons did not help.

### Comparison with published numbers

| setting | ours | published |
|---|---|---|
| VISUELLE 2.0 item-shop SO-fore 2-10, authors' split | **0.845** (lgbm_image_tweedie_date, 1 seed) | 0.857 best; 0.874 RNN without images |
| same, our season split | 0.846 | — |
| VISUELLE 2.0 item-shop new product (weeks 1–12), authors' split | **0.814** (lgbm_image_tweedie_date, 1 seed; kNN image 0.846) | 0.890 (RNN with image) |
| same, our season split | 0.814 (kNN image 0.827, category_curve 0.867) | — |
| `naive_last` sanity check, authors' split | 1.164 | 1.182 |
| new product, 6 weeks | 0.720 (VISUELLE 2.0) | 0.52–0.55 best, kNN 0.598 (VISUELLE **1.0**, a different dataset) |

The authors' item-shop split lets ~67% of test products also appear in training
(other shops) and includes training rows released after the test period, so it
is reference-only. For item-shop new products this leak would favour lookup
models, yet our season split (no leak) gives the same 0.814. Item-shop new-product
forecasts are nearly unbiased (Bias −0.04). The 6-week new-product numbers are not directly comparable;
relative to kNN our gain (8–12%) is similar to the published one (8–13%).

### Why new-product forecasts are ~30% low on VISUELLE 2.0

Item-shop and so_fore forecasts are nearly unbiased; only product-level
new-product forecasts are low. Two causes, neither a stockout effect (only 0.6%
of item-shop weeks are stockouts in VISUELLE 2.0):

1. **Distribution breadth grows across seasons.** Sales per shop stay at ~12
   units per product, but shops per product rise from 14 (SS17) to 23 (SS19/AW19),
   so test seasons sell more than any training average. Attributes cannot see
   this; a real allocation plan (`n_shops`) would.
2. **Out-of-sample shrinkage.** Sales are dominated by a few hits that new
   products cannot be told apart from; predictions concentrate and their mean
   falls below the training mean. Stronger regularisation lowers the bias
   (−0.32 → −0.17) but raises WAPE (0.756 → 0.806): WAPE rewards
   under-forecasting skewed sales. The order step handles this with quantiles
   instead of rescaling.

### Initial buy (newsvendor), new products, 12 weeks

Order = the critical-ratio quantile of predicted total demand,
r = (price − cost) / (price − salvage). `lgbm_total_q` predicts quantiles of the
12-week total directly. Score = profit as a share of perfect-foresight profit.
Cost scenarios (as a share of price): low margin cost 0.6 / salvage 0.2
(r = 0.5), typical 0.4 / 0.1 (r = 0.67), high margin 0.25 / 0.1 (r = 0.83).

| policy | VISUELLE 2.0 (vs sales) low / typical / high | synthetic (vs true demand) low / typical / high |
|---|---|---|
| order = mean forecast, knn_attributes | 0.197 / 0.377 / 0.485 | 0.441 / 0.508 / 0.548 |
| order = mean forecast, best lgbm | **0.297** / 0.400 / 0.461 | 0.443 / 0.495 / 0.526 |
| newsvendor, category quantiles | 0.238 / 0.355 / 0.519 | 0.323 / 0.426 / 0.583 |
| newsvendor, lgbm_total_q | 0.288 / **0.405** / **0.575** | 0.420 / 0.519 / 0.646 |
| newsvendor, lgbm_total_q_unc (stockout-corrected) | 0.290 / 0.406 / 0.577 | 0.447 / 0.549 / 0.677 |
| newsvendor, lgbm_total_q_cal (recalibrated levels) | 0.285 / **0.411** / **0.593** | 0.426 / 0.533 / 0.670 |
| newsvendor, lgbm_total_q_cal_unc | 0.286 / 0.410 / 0.593 | **0.451** / **0.557** / **0.689** |

VISUELLE: mean of 3 model seeds; synthetic: mean of 3 data seeds (profit sd ≤ 0.02).
* The newsvendor order gains most for high-margin products (+19% profit vs kNN
  on VISUELLE): the mean forecast under-buys and loses half the demand.
* In absolute terms only 30–68% of perfect-foresight profit is captured; the
  limit is forecast accuracy for new products, not the order rule.
* VISUELLE is scored against sales (stockout-capped), which flatters small orders.
* Raw 80% intervals of total demand cover only ~69–72% (too narrow). `_cal`
  (`models.Recalibrated`) remaps quantile levels using the last two training seasons,
  each predicted from strictly earlier seasons: coverage becomes 0.80–0.82 and
  profit rises in the typical / high-margin scenarios. It learns from past errors, so
  it also moves orders up when past seasons were under-forecast.

### Two-stage buying (initial buy + reorder after week 2)

`scripts/run_two_stage.py`: before launch buy the q-quantile of weeks 1–2 demand; after
week 2 forecast weeks 3–12 from the observed (our-stock-capped) sales and reorder up to
the critical-ratio quantile (reorder units cost +10%). **Assumes the reorder arrives at
the start of week 3**, which is optimistic for most supply chains.

| policy | VISUELLE 2.0 (vs sales) low / typical / high | synthetic (vs true demand) |
|---|---|---|
| single buy (newsvendor, recalibrated) | 0.284 / 0.410 / 0.593 | 0.426 / 0.533 / 0.670 |
| two-stage, first buy q50 | 0.396 / 0.470 / 0.539 | 0.314 / 0.430 / 0.559 |
| two-stage, first buy q70 | 0.517 / 0.614 / 0.700 | 0.357 / 0.480 / 0.611 |
| two-stage, first buy q90 | **0.569** / **0.715** / **0.824** | 0.394 / 0.520 / 0.653 |

On VISUELLE 2.0 two weeks of sales are very informative (so_fore WAPE 0.35 vs 0.72
pre-launch), so reordering lifts profit by ~75% in the typical scenario and cuts lost
sales from 45% to 16%. On the synthetic data early weeks say less, so a single buy
stays better: the value of a reorder depends on how much early sales reveal.

### Stockout correction (demand unconstraining)

Stockout weeks are replaced by `max(sales, level × shape)` (own pre-stockout
level, category profile of never-stocked-out products), per shop for VISUELLE.
On synthetic data training sales go from 79% to 91% of true demand, new-product
bias vs true demand from −0.32 to −0.21 and WAPE vs demand from 0.699 to 0.681
(lgbm_tweedie_date, 3 seeds). On VISUELLE 2.0 it changes almost nothing (+0.17%
units), because stockouts are rare there.

### Synthetic baselines (800 products/season, mean over 3 seeds)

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

## Adding a model

Subclass `models.base.Forecaster`, implement `fit(products, sales, task)` and
`predict(products, observed, task)` returning `product_id, week, yhat`
(optionally `q10/q50/q90`), and add it to `make_models` in `scripts/run_benchmark.py`.
Compare against `category_curve` and `knn_attributes`. For ordering, implement
`predict_quantiles(products, observed, task)` returning a product × probability
table (see `models/total_quantile.py`).

## License

Apache-2.0 (code). Datasets keep their own licenses.
