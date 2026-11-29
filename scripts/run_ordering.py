"""Initial-buy (newsvendor) evaluation for new products.

    python scripts/run_ordering.py --data synthetic --seeds 0 1 2
    python scripts/run_ordering.py --data visuelle2 \
        [--image-emb data/visuelle2/image_emb_dinov2_small.npz] [--model-seeds 0 1 2]

For each held-out season and cost scenario, every policy orders a quantity per
product before launch; orders are scored on profit, lost sales and leftovers over
the horizon (see ``apparel_forecast.ordering``).

Policies
  point:<model>          order = point (mean) forecast of the total
  newsvendor:<model>     order = critical-ratio quantile of a total-demand distribution
                         (suffix _cal: quantile levels recalibrated on past seasons)

Real data is scored against sales (stockout-censored, so lost sales are understated);
synthetic data is also scored against true demand ("vs_demand" rows).
Only scores are written; no model is saved.
"""
import argparse
from pathlib import Path

import pandas as pd

from apparel_forecast.data import visuelle2
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import (CategoryCurve, CategoryTotalQuantiles, KNNAttributes, LGBMForecaster,
                                     LGBMTotalQuantiles, PointTotal, Recalibrated,
                                     Unconstrained)
from apparel_forecast.models.total_quantile import WIDE_GRID, target_totals
from apparel_forecast.ordering import SCENARIOS, distribution_scores, evaluate_orders, newsvendor_orders
from apparel_forecast.tasks import NEW_PRODUCT, Task, make_folds


def make_policies(seed: int, emb=None) -> list:
    def lgbm(**kw):
        if emb is not None:
            from apparel_forecast.models import LGBMImageForecaster
            return LGBMImageForecaster(emb, seed=seed, date_features=True, **kw)
        return LGBMForecaster(seed=seed, date_features=True, **kw)

    return [
        lambda: PointTotal(CategoryCurve()),
        lambda: PointTotal(KNNAttributes()),
        lambda: PointTotal(lgbm(objective="tweedie")),
        lambda: CategoryTotalQuantiles(),
        lambda: LGBMTotalQuantiles(lgbm(), seed=seed),
        lambda: Recalibrated(lambda: LGBMTotalQuantiles(lgbm(), quantiles=WIDE_GRID, seed=seed)),
    ]


def run_fold(fold, task, policies, demand=None):
    rows = []
    actual = target_totals(fold.test_target, task).reindex(fold.test_products["product_id"]).fillna(0.0)
    truth = {"sales": actual}
    if demand is not None:
        d = demand[demand["product_id"].isin(actual.index)].rename(columns={"demand": "sales"})
        truth["vs_demand"] = target_totals(d, task).reindex(actual.index).fillna(0.0)
    price = fold.test_products.set_index("product_id")["launch_price"]
    for make in policies:
        pol = make()
        pol.fit(fold.train_products, fold.train_sales, task)
        Q = pol.predict_quantiles(fold.test_products, fold.test_observed, task)
        kind = "point" if pol.name.startswith("point:") else "newsvendor"  # _unc keeps the prefix
        name = pol.name if kind == "point" else f"newsvendor:{pol.name}"
        for against, y in truth.items():
            dist = distribution_scores(Q, y) if kind == "newsvendor" else {}
            for c in SCENARIOS:
                r = evaluate_orders(newsvendor_orders(Q, c), y, price, c)
                rows.append({"test_season": fold.test_season, "against": against, "scenario": c.name,
                             "ratio": round(c.critical_ratio, 3), "policy": name, **r, **dist})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "visuelle2"], default="synthetic")
    ap.add_argument("--root", default="data/visuelle2")
    ap.add_argument("--image-emb")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="synthetic data seeds")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--n-per-season", type=int, default=800)
    ap.add_argument("--unconstrain", action="store_true",
                    help="also run every model trained on stockout-corrected demand (suffix _unc)")
    ap.add_argument("--out", default="results/ordering")
    args = ap.parse_args()

    task = Task(NEW_PRODUCT.name, 0, horizon=args.horizon)
    emb = None
    if args.image_emb:
        from apparel_forecast.features.image import load_embeddings
        emb = load_embeddings(args.image_emb)

    datasets = []
    if args.data == "synthetic":
        for s in args.seeds:
            p, sl, d = generate(n_per_season=args.n_per_season, seed=s)
            datasets.append((s, p, sl, d, None))
    else:
        source = None
        if args.unconstrain:
            source = visuelle2.load(args.root, level="item_shop")  # stockouts are corrected per shop
            p, sl = visuelle2.aggregate_to_product(*source)
        else:
            p, sl = visuelle2.load(args.root, level="product")
        datasets.append((None, p, sl, None, source))

    rows = []
    for data_seed, p, sl, d, source in datasets:
        for ms in args.model_seeds:
            policies = make_policies(ms, emb)
            if args.unconstrain:
                policies += [lambda m=m: Unconstrained(m(), source) for m in policies]
            for fold in make_folds(p, sl, task):
                for r in run_fold(fold, task, policies, d):
                    rows.append({"data_seed": data_seed, "model_seed": ms, **r})
    res = pd.DataFrame(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "folds.csv", index=False)
    keys = ["against", "scenario", "ratio", "policy"]
    rep = "data_seed" if args.data == "synthetic" and len(args.seeds) > 1 else "model_seed"
    per_rep = res.drop(columns=["test_season"]).groupby(keys + [rep], sort=False).mean(numeric_only=True)
    g = per_rep.groupby(keys, sort=False)
    cols = [c for c in ("profit_ratio", "lost_share", "leftover_share", "order_vs_demand",
                        "pinball_rel", "cover80") if c in per_rep.columns]
    summary = g[cols].mean().round(3)
    if per_rep.index.get_level_values(rep).nunique() > 1:
        summary = summary.join(g[["profit_ratio"]].std().round(3).add_suffix("_sd"))
    summary.to_csv(out / "summary.csv")
    print(summary.to_markdown())


if __name__ == "__main__":
    main()
