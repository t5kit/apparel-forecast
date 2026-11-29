"""Run the orthodox benchmark.

    python scripts/run_benchmark.py --data synthetic
    python scripts/run_benchmark.py --data csv --products products.csv --sales sales.csv
    python scripts/run_benchmark.py --data visuelle2 --root data/visuelle2 [--level item_shop]
        [--image-emb data/visuelle2/image_emb_dinov2_small.npz]
        [--model-seeds 0 1 2] [--only category_curve,knn_attributes,lgbm_tweedie]
        [--horizon 6] [--tasks new_product]

`--seed` seeds the synthetic data; `--model-seeds` seeds the models (LightGBM etc.),
and the summary then reports mean and sd over model seeds.
Only code and scores are published; trained weights are never written to disk.
"""
import argparse
from pathlib import Path

import pandas as pd

from apparel_forecast.backtest import run
from apparel_forecast.data import SchemaError, load_csv, validate
from apparel_forecast.data import visuelle2
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import (CategoryCurve, GlobalCurve, KNNAttributes, LevelShapeForecaster,
                                     LGBMForecaster, Naive, Unconstrained)
from apparel_forecast.tasks import TASKS, Task


def make_models(seed: int = 0, emb=None) -> list:
    q = (0.1, 0.5, 0.9)
    models = [
        GlobalCurve,
        CategoryCurve,
        KNNAttributes,
        Naive,
        lambda: LGBMForecaster(objective="tweedie", seed=seed),
        lambda: LGBMForecaster(objective="tweedie", seed=seed, recency_halflife=2),
        lambda: LGBMForecaster(objective="tweedie", seed=seed, date_features=True),
        lambda: LGBMForecaster(objective="tweedie", seed=seed, recency_halflife=2, date_features=True),
        lambda: LGBMForecaster(quantiles=q, seed=seed),
        lambda: LGBMForecaster(quantiles=q, point="q50", seed=seed),  # median as point (reference)
        lambda: LevelShapeForecaster(shape="category", seed=seed),
        lambda: LevelShapeForecaster(shape="params", seed=seed),
        lambda: LevelShapeForecaster(shape="cluster", seed=seed),
    ]
    if emb is not None:
        from apparel_forecast.models import KNNImage, LGBMImageForecaster
        models += [
            lambda: KNNImage(emb),
            lambda: LGBMImageForecaster(emb, objective="tweedie", seed=seed),
            lambda: LGBMImageForecaster(emb, objective="tweedie", seed=seed, recency_halflife=2),
            lambda: LGBMImageForecaster(emb, objective="tweedie", seed=seed, date_features=True),
            lambda: LGBMImageForecaster(emb, objective="tweedie", seed=seed, recency_halflife=2,
                                        date_features=True),
        ]
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "csv", "visuelle2"], default="synthetic")
    ap.add_argument("--products")
    ap.add_argument("--sales")
    ap.add_argument("--root", default="data/visuelle2", help="VISUELLE 2.0 folder")
    ap.add_argument("--level", choices=["product", "item_shop"], default="product")
    ap.add_argument("--image-emb", help="embedding .npz (adds knn_image and lgbm_image models)")
    ap.add_argument("--seed", type=int, default=0, help="synthetic data seed")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", help="comma-separated model names to run")
    ap.add_argument("--n-per-season", type=int, default=800)
    ap.add_argument("--horizon", type=int, default=12, help="forecast horizon in weeks")
    ap.add_argument("--tasks", default="new_product,so_fore", help="comma-separated task names")
    ap.add_argument("--unconstrain", action="store_true",
                    help="also run every model trained on stockout-corrected demand (suffix _unc)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    demand = source = None
    if args.data == "synthetic":
        products, sales, demand = generate(n_per_season=args.n_per_season, seed=args.seed)
    elif args.data == "visuelle2" and args.unconstrain and args.level == "product":
        source = visuelle2.load(args.root, level="item_shop")  # stockouts are corrected per shop
        products, sales = visuelle2.aggregate_to_product(*source)
    elif args.data == "visuelle2":
        products, sales = visuelle2.load(args.root, level=args.level)
    else:
        if not (args.products and args.sales):
            ap.error("--data csv needs --products and --sales (format: see README, 'Your own data')")
        try:
            products, sales = load_csv(args.products, args.sales)
        except SchemaError as e:
            raise SystemExit(f"Input data problem:\n{e}\n\nSee README, 'Your own data'.")
    validate(products, sales)

    emb = None
    if args.image_emb:
        from apparel_forecast.features.image import load_embeddings
        emb = load_embeddings(args.image_emb)
    only = set(args.only.split(",")) if args.only else None
    tasks = [Task(n, TASKS[n].n_obs, horizon=args.horizon) for n in args.tasks.split(",")]

    res = []
    for ms in args.model_seeds:
        models = make_models(ms, emb)
        if args.unconstrain:
            models += [lambda m=m: Unconstrained(m(), source) for m in models]
        if only:
            models = [m for m in models if m().name in only]
        for t in tasks:
            res.append(run(products, sales, t, models, demand=demand).assign(model_seed=ms))
    allres = pd.concat(res)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allres.to_csv(out / "folds.csv", index=False)

    per_seed = (allres.drop(columns=["test_season"])
                .groupby(["task", "model", "model_seed"], sort=False).mean())
    g = per_seed.groupby(["task", "model"], sort=False)
    summary = g.mean().round(3)
    if len(args.model_seeds) > 1:
        sd = g.std().round(3).add_suffix("_sd")
        summary = summary.join(sd[[c for c in sd.columns if c[:-3] in ("WAPE", "WAPE_total", "Bias")]])
    summary.to_csv(out / "summary.csv")
    print(summary.to_markdown())


if __name__ == "__main__":
    main()
