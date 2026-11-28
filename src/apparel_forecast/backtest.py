"""Season-based backtest: fit on past seasons, score on the held-out season."""
from __future__ import annotations

import time

import pandas as pd

from . import metrics as M
from .tasks import make_folds


def evaluate(pred: pd.DataFrame, target: pd.DataFrame, demand: pd.DataFrame | None = None) -> dict:
    m = target[["product_id", "week", "sales"]].merge(pred, on=["product_id", "week"], how="left")
    if m["yhat"].isna().any():
        raise ValueError("model did not predict every (product, week) in the target")
    r = {
        "WAPE": M.wape(m["sales"], m["yhat"]),
        "WAPE_total": M.total_wape(target, pred),
        "MAE": M.mae(m["sales"], m["yhat"]),
        "Bias": M.bias(m["sales"], m["yhat"]),
    }
    if {"q10", "q90"} <= set(m.columns):
        r["Pinball90"] = M.pinball(m["sales"], m["q90"], 0.9)
        r["Cover80"] = M.coverage(m["sales"], m["q10"], m["q90"])
    if demand is not None:  # synthetic only: score against true, uncensored demand
        d = m.merge(demand, on=["product_id", "week"])
        r["WAPE_vs_demand"] = M.wape(d["demand"], d["yhat"])
        r["Bias_vs_demand"] = M.bias(d["demand"], d["yhat"])
    return r


def run(products, sales, task, model_factories, demand=None, n_test_seasons=2):
    rows = []
    for fold in make_folds(products, sales, task, n_test_seasons=n_test_seasons):
        for make in model_factories:
            model = make()
            if task.name not in model.tasks:
                continue
            t0 = time.time()
            model.fit(fold.train_products, fold.train_sales, task)
            pred = model.predict(fold.test_products, fold.test_observed, task)
            r = evaluate(pred, fold.test_target, demand)
            rows.append({"task": task.name, "test_season": fold.test_season,
                         "model": model.name, "sec": round(time.time() - t0, 1), **r})
    return pd.DataFrame(rows)
