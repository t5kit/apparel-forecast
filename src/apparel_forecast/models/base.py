"""Common model interface.

    model.fit(train_products, train_sales, task)
    model.predict(test_products, test_observed, task) -> DataFrame
        columns: product_id, week, yhat  [, q10, q50, q90]

`test_observed` holds weeks 1..task.n_obs (empty for new_product).
Models must not look at anything else about the test season.
"""
from __future__ import annotations

import pandas as pd


class Forecaster:
    name = "base"
    tasks = ("new_product", "so_fore")  # tasks this model supports

    def fit(self, products: pd.DataFrame, sales: pd.DataFrame, task) -> "Forecaster":
        raise NotImplementedError

    def predict(self, products: pd.DataFrame, observed: pd.DataFrame, task) -> pd.DataFrame:
        raise NotImplementedError


def wide(sales: pd.DataFrame, weeks, col="sales") -> pd.DataFrame:
    """product_id x week matrix, missing weeks filled with 0."""
    w = sales[sales["week"].isin(weeks)].pivot_table(
        index="product_id", columns="week", values=col, aggfunc="sum")
    return w.reindex(columns=list(weeks)).fillna(0.0)


def long(mat: pd.DataFrame, weeks) -> pd.DataFrame:
    """Inverse of wide(): keep only `weeks`, return product_id, week, yhat."""
    m = mat[list(weeks)].copy()
    m.columns.name = "week"
    out = m.stack().rename("yhat").reset_index()
    out["week"] = out["week"].astype(int)
    return out
