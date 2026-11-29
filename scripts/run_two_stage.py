"""Single initial buy vs. two-stage buying (initial buy + reorder after week n_obs).

    python scripts/run_two_stage.py --data synthetic --seeds 0 1 2
    python scripts/run_two_stage.py --data visuelle2 --image-emb data/visuelle2/image_emb_dinov2_small.npz

single     order the critical-ratio quantile of 12-week demand before launch.
two_stage  before launch, buy the ``--first-quantile`` quantile of weeks 1..n_obs demand;
           after week n_obs, forecast weeks n_obs+1..12 from the (our-stock-capped) observed
           sales and reorder up to its critical-ratio quantile (reorder cost includes
           ``--reorder-premium``). The reorder is assumed to arrive at the start of week n_obs+1.

All distributions are LightGBM total-demand quantiles with past-season recalibration.
Real data is scored against sales (stockout-capped); synthetic also against true demand.
Only scores are written; no model is saved.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apparel_forecast.data import visuelle2
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import LGBMForecaster, LGBMTotalQuantiles, Recalibrated
from apparel_forecast.models.base import wide
from apparel_forecast.models.total_quantile import WIDE_GRID
from apparel_forecast.ordering import (SCENARIOS, Costs, evaluate_orders, evaluate_two_stage, newsvendor_orders,
                                       quantile_at, serve_weeks)
from apparel_forecast.tasks import NEW_PRODUCT, SO_FORE, Task, make_folds


def dist_model(emb, seed):
    def base():
        if emb is not None:
            from apparel_forecast.models import LGBMImageForecaster
            return LGBMImageForecaster(emb, seed=seed, date_features=True)
        return LGBMForecaster(seed=seed, date_features=True)
    return Recalibrated(lambda: LGBMTotalQuantiles(base(), quantiles=WIDE_GRID, seed=seed))


def run_fold(fold, truth_weekly, emb, seed, first_quantiles, premium):
    n_obs, H = SO_FORE.n_obs, SO_FORE.horizon
    early_task = Task("new_product", 0, horizon=n_obs)
    trp, trs = fold.train_products, fold.train_sales
    m_single = dist_model(emb, seed).fit(trp, trs, NEW_PRODUCT)
    m_early = dist_model(emb, seed).fit(trp, trs, early_task)
    m_late = dist_model(emb, seed).fit(trp, trs, SO_FORE)

    tep = fold.test_products
    ids = tep["product_id"].to_numpy()
    price = tep["launch_price"].to_numpy(float)
    D = truth_weekly.reindex(ids).fillna(0.0).to_numpy()
    early, late = D[:, :n_obs], D[:, n_obs:].sum(axis=1)
    no_obs = fold.test_observed.iloc[:0]
    Q_single = m_single.predict_quantiles(tep, no_obs, NEW_PRODUCT).reindex(ids)
    Q_early = m_early.predict_quantiles(tep, no_obs, early_task).reindex(ids)

    rows = []
    for c in SCENARIOS:
        y = pd.Series(D.sum(axis=1), index=ids)
        r = evaluate_orders(newsvendor_orders(Q_single, c), y, pd.Series(price, index=ids), c)
        rows.append({"scenario": c.name, "policy": "single", **r})
        c2 = Costs(c.name, min(c.cost_rate * (1 + premium), 0.99), c.salvage_rate)
        for a in first_quantiles:
            first = np.round(quantile_at(Q_early, a).clip(lower=0).to_numpy())
            sold, out, left = serve_weeks(first, early)
            obs = pd.DataFrame({"product_id": np.repeat(ids, n_obs), "week": np.tile(np.arange(1, n_obs + 1), len(ids)),
                                "sales": sold.ravel(), "stockout": out.ravel()})
            Q_late = m_late.predict_quantiles(tep, obs, SO_FORE).reindex(ids)
            target = quantile_at(Q_late, c2.critical_ratio).to_numpy()
            second = np.round(np.clip(target - left, 0, None))
            r = evaluate_two_stage(first, second, early, late, price, c, premium)
            rows.append({"scenario": c.name, "policy": f"two_stage_q{int(a * 100)}", **r})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "visuelle2"], default="synthetic")
    ap.add_argument("--root", default="data/visuelle2")
    ap.add_argument("--image-emb")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="synthetic data seeds")
    ap.add_argument("--first-quantiles", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    ap.add_argument("--reorder-premium", type=float, default=0.1)
    ap.add_argument("--out", default="results/two_stage")
    args = ap.parse_args()

    emb = None
    if args.image_emb:
        from apparel_forecast.features.image import load_embeddings
        emb = load_embeddings(args.image_emb)

    datasets = []
    if args.data == "synthetic":
        for s in args.seeds:
            p, sl, d = generate(seed=s)
            datasets.append((s, p, sl, {"sales": sl, "vs_demand": d.rename(columns={"demand": "sales"})}))
    else:
        p, sl = visuelle2.load(args.root)
        datasets.append((0, p, sl, {"sales": sl}))

    weeks = range(1, SO_FORE.horizon + 1)
    rows = []
    for seed, p, sl, truths in datasets:
        for fold in make_folds(p, sl, NEW_PRODUCT):
            for against, t in truths.items():
                tw = wide(t[t["product_id"].isin(fold.test_products["product_id"])], weeks)
                for r in run_fold(fold, tw, emb, 0, args.first_quantiles, args.reorder_premium):
                    rows.append({"data_seed": seed, "test_season": fold.test_season, "against": against, **r})
    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "folds.csv", index=False)
    keys = ["against", "scenario", "policy"]
    per = res.drop(columns="test_season").groupby(keys + ["data_seed"], sort=False).mean(numeric_only=True)
    g = per.groupby(keys, sort=False)
    summary = g.mean().round(3)
    if len(datasets) > 1:
        summary = summary.join(g[["profit_ratio"]].std().round(3).add_suffix("_sd"))
    summary.to_csv(out / "summary.csv")
    print(summary.to_markdown())


if __name__ == "__main__":
    main()
