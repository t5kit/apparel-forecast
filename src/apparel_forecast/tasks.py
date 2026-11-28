"""Forecasting tasks and season-based backtest splits.

Two orthodox apparel tasks (following the VISUELLE literature):

new_product  (n_obs=0)
    Before launch: predict weekly sales for weeks 1..H from attributes only.
    Drives the initial buy quantity.

so_fore      (n_obs=2)
    Short-observation forecasting: after the first n_obs weeks on sale,
    predict weeks n_obs+1..H. Drives replenishment / markdown decisions.

Splits are by *season*, never random: train on every season strictly before
the test season. Random product splits leak trends and same-season effects.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Task:
    name: str
    n_obs: int
    horizon: int = 12

    @property
    def target_weeks(self):
        return list(range(self.n_obs + 1, self.horizon + 1))


NEW_PRODUCT = Task("new_product", n_obs=0)
SO_FORE = Task("so_fore", n_obs=2)
TASKS = {t.name: t for t in (NEW_PRODUCT, SO_FORE)}


def season_order(products: pd.DataFrame) -> list[str]:
    s = products[["season", "year", "season_type"]].drop_duplicates()
    s = s.assign(k=s["year"] * 2 + (s["season_type"] == "AW").astype(int))
    return s.sort_values("k")["season"].tolist()


@dataclass
class Fold:
    test_season: str
    train_products: pd.DataFrame
    train_sales: pd.DataFrame
    test_products: pd.DataFrame
    test_observed: pd.DataFrame   # weeks 1..n_obs of test products (model input)
    test_target: pd.DataFrame     # weeks n_obs+1..H of test products (ground truth)


def make_folds(products, sales, task: Task, n_test_seasons: int = 2, min_train_seasons: int = 2):
    order = season_order(products)
    test_seasons = order[-n_test_seasons:]
    folds = []
    for ts in test_seasons:
        idx = order.index(ts)
        if idx < min_train_seasons:
            continue
        train_seasons = order[:idx]
        trp = products[products["season"].isin(train_seasons)]
        tep = products[products["season"] == ts]
        trs = sales[sales["product_id"].isin(trp["product_id"]) & (sales["week"] <= task.horizon)]
        tes = sales[sales["product_id"].isin(tep["product_id"])]
        folds.append(Fold(
            test_season=ts,
            train_products=trp.reset_index(drop=True),
            train_sales=trs.reset_index(drop=True),
            test_products=tep.reset_index(drop=True),
            test_observed=tes[tes["week"] <= task.n_obs].reset_index(drop=True),
            test_target=tes[tes["week"].isin(task.target_weeks)].reset_index(drop=True),
        ))
    return folds
