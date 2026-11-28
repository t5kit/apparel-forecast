"""Run the orthodox benchmark.

    python scripts/run_benchmark.py --data synthetic
    python scripts/run_benchmark.py --data csv --products products.csv --sales sales.csv

Only code and scores are published; trained weights are never written to disk.
"""
import argparse
from pathlib import Path

import pandas as pd

from apparel_forecast.backtest import run
from apparel_forecast.data import validate
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import CategoryCurve, GlobalCurve, KNNAttributes, LGBMForecaster, Naive
from apparel_forecast.tasks import TASKS

MODELS = [
    GlobalCurve,
    CategoryCurve,
    KNNAttributes,
    Naive,
    lambda: LGBMForecaster(objective="tweedie"),
    lambda: LGBMForecaster(quantiles=(0.1, 0.5, 0.9)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "csv"], default="synthetic")
    ap.add_argument("--products")
    ap.add_argument("--sales")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-season", type=int, default=800)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    demand = None
    if args.data == "synthetic":
        products, sales, demand = generate(n_per_season=args.n_per_season, seed=args.seed)
    else:
        products = pd.read_csv(args.products, parse_dates=["release_date"])
        sales = pd.read_csv(args.sales)
    validate(products, sales)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allres = pd.concat([run(products, sales, t, MODELS, demand=demand) for t in TASKS.values()])
    allres.to_csv(out / "folds.csv", index=False)

    summary = allres.drop(columns=["test_season"]).groupby(["task", "model"], sort=False).mean().round(3)
    summary.to_csv(out / "summary.csv")
    print(summary.to_markdown())


if __name__ == "__main__":
    main()
