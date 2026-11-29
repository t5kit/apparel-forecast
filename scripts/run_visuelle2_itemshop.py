"""VISUELLE 2.0 at item-shop level: SO-fore 2-10 (weeks 3-12 from weeks 1-2) and,
with ``--tasks new_product``, zero-observation forecasts of weeks 1-12.

    python scripts/run_visuelle2_itemshop.py --root data/visuelle2
    python scripts/run_visuelle2_itemshop.py --tasks new_product,so_fore --image-emb ...

Two splits:
  season  our protocol: train on strictly earlier seasons, test on SS19 / AW19.
  paper   reference only: the authors' stfore_train / stfore_test item-shop pairs,
          to compare with the published SO-fore2-10 table. It is NOT our protocol:
          ~67% of test products also appear in training (other shops) and ~20% of
          training rows are released after the first test release, so scores are
          optimistic. For new_product this matters more: the same product (same image
          and attributes) is often in training at another shop, so kNN-like models can
          look up its sales there. The paper reports one such row (WAPE 89.02).

Only scores are written; no model is saved.
"""
import argparse
from pathlib import Path

import pandas as pd

from apparel_forecast.backtest import evaluate, run
from apparel_forecast.data import visuelle2
from apparel_forecast.models import CategoryCurve, KNNAttributes, LevelShapeForecaster, LGBMForecaster, Naive
from apparel_forecast.tasks import TASKS, Fold

MODELS = [
    Naive,
    CategoryCurve,
    KNNAttributes,
    lambda: LGBMForecaster(objective="tweedie"),
    lambda: LGBMForecaster(objective="tweedie", date_features=True),
    lambda: LevelShapeForecaster(shape="cluster"),
]


def paper_fold(root, products, sales, task) -> Fold:
    ids = lambda f: set(pd.read_csv(Path(root) / f, usecols=["external_code", "retail"])
                        .astype(str).agg("_".join, axis=1))
    tr_ids, te_ids = ids("stfore_train.csv"), ids("stfore_test.csv")
    trp = products[products["product_id"].isin(tr_ids)].reset_index(drop=True)
    tep = products[products["product_id"].isin(te_ids)].reset_index(drop=True)
    tes = sales[sales["product_id"].isin(te_ids)]
    return Fold(
        test_season="paper_split",
        train_products=trp,
        train_sales=sales[sales["product_id"].isin(tr_ids)].reset_index(drop=True),
        test_products=tep,
        test_observed=tes[tes["week"] <= task.n_obs].reset_index(drop=True),
        test_target=tes[tes["week"].isin(task.target_weeks)].reset_index(drop=True),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/visuelle2")
    ap.add_argument("--out", default="results/visuelle2_itemshop")
    ap.add_argument("--tasks", default="so_fore", help="comma list of new_product, so_fore")
    ap.add_argument("--image-emb", help="embedding .npz (adds knn_image and lgbm_image)")
    args = ap.parse_args()

    models = list(MODELS)
    if args.image_emb:
        from apparel_forecast.features.image import load_embeddings
        from apparel_forecast.models import KNNImage, LGBMImageForecaster
        emb = load_embeddings(args.image_emb)
        models += [lambda: KNNImage(emb), lambda: LGBMImageForecaster(emb, objective="tweedie"),
                   lambda: LGBMImageForecaster(emb, objective="tweedie", date_features=True)]

    products, sales = visuelle2.load(args.root, level="item_shop")
    res = []
    for name in args.tasks.split(","):
        task = TASKS[name]
        res.append(run(products, sales, task, models).assign(split="season"))
        fold = paper_fold(args.root, products, sales, task)
        rows = []
        for make in models:
            m = make()
            m.fit(fold.train_products, fold.train_sales, task)
            r = evaluate(m.predict(fold.test_products, fold.test_observed, task), fold.test_target)
            rows.append({"task": task.name, "test_season": fold.test_season, "model": m.name, **r})
        res.append(pd.DataFrame(rows).assign(split="paper"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allres = pd.concat(res)
    allres.to_csv(out / "folds.csv", index=False)
    summary = (allres.groupby(["task", "split", "model"], sort=False)[["WAPE", "WAPE_total", "MAE", "Bias"]]
               .mean().round(3))
    summary.to_csv(out / "summary.csv")
    print(summary.to_markdown())


if __name__ == "__main__":
    main()
