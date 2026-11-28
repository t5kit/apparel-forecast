"""Simple, explainable baselines. Any fancy model must beat these.

Curve models predict a full 1..H lifecycle curve per product. For so_fore
they are rescaled so that the curve matches the observed first weeks
("analogue forecasting" — what planners do by hand with similar past items).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder

from ..data.schema import CATEGORICAL_ATTRS
from .base import Forecaster, long, wide


def _rescale(curves: pd.DataFrame, observed: pd.DataFrame, task, shrink: float = 2.0):
    """Scale each product's curve by observed / expected over the first n_obs weeks.

    `shrink` (in units) pulls the ratio towards 1 when early sales are tiny.
    """
    if task.n_obs == 0:
        return curves
    obs_weeks = list(range(1, task.n_obs + 1))
    obs = wide(observed, obs_weeks).reindex(curves.index).fillna(0.0).sum(axis=1)
    exp = curves[obs_weeks].sum(axis=1)
    ratio = (obs + shrink) / (exp + shrink)
    return curves.mul(ratio, axis=0)


class _CurveModel(Forecaster):
    def _curves(self, products) -> pd.DataFrame:  # index product_id, columns weeks 1..H
        raise NotImplementedError

    def predict(self, products, observed, task):
        curves = _rescale(self._curves(products), observed, task)
        return long(curves, task.target_weeks)


class GlobalCurve(_CurveModel):
    """Average lifecycle curve over all training products."""
    name = "global_curve"

    def fit(self, products, sales, task):
        self.weeks = list(range(1, task.horizon + 1))
        self.curve = wide(sales, self.weeks).mean(axis=0)
        return self

    def _curves(self, products):
        return pd.DataFrame(np.tile(self.curve.values, (len(products), 1)),
                            index=products["product_id"], columns=self.weeks)


class CategoryCurve(_CurveModel):
    """Average curve per (category, season_type); falls back to global."""
    name = "category_curve"
    keys = ["category", "season_type"]

    def fit(self, products, sales, task):
        self.weeks = list(range(1, task.horizon + 1))
        w = wide(sales, self.weeks).join(products.set_index("product_id")[self.keys])
        self.table = w.groupby(self.keys)[self.weeks].mean()
        self.global_ = w[self.weeks].mean()
        return self

    def _curves(self, products):
        idx = pd.MultiIndex.from_frame(products[self.keys])
        c = self.table.reindex(idx)
        c = c.fillna(self.global_)
        c.index = products["product_id"]
        return c


class KNNAttributes(_CurveModel):
    """Mean curve of the k most similar past products (one-hot attributes + log price)."""
    name = "knn_attributes"

    def __init__(self, k: int = 30):
        self.k = k

    def _x(self, products, fit=False):
        cat = products[CATEGORICAL_ATTRS]
        if fit:
            self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat)
            self.p_mu = np.log(products["launch_price"]).mean()
            self.p_sd = np.log(products["launch_price"]).std() + 1e-9
        price = ((np.log(products["launch_price"]) - self.p_mu) / self.p_sd).to_numpy()[:, None]
        return np.hstack([self.enc.transform(cat), 0.5 * price])

    def fit(self, products, sales, task):
        self.weeks = list(range(1, task.horizon + 1))
        self.train_curves = wide(sales, self.weeks).reindex(products["product_id"]).fillna(0.0).to_numpy()
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(self._x(products, fit=True))
        return self

    def _curves(self, products):
        _, idx = self.nn.kneighbors(self._x(products))
        c = self.train_curves[idx].mean(axis=1)
        return pd.DataFrame(c, index=products["product_id"], columns=self.weeks)


class Naive(Forecaster):
    """Repeat the last observed week. so_fore only."""
    name = "naive_last"
    tasks = ("so_fore",)

    def fit(self, products, sales, task):
        return self

    def predict(self, products, observed, task):
        last = wide(observed, [task.n_obs]).reindex(products["product_id"]).fillna(0.0)[task.n_obs]
        mat = pd.DataFrame({w: last for w in task.target_weeks})
        return long(mat, task.target_weeks)
