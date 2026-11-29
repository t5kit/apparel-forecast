"""Level x shape model: forecast = (total units over the target weeks) x (weekly share).

Motivation: lifecycle curves follow a few recurring shapes, while the height
varies a lot between products. On VISUELLE 2.0 almost all error comes from
the level, so the two parts are modelled separately:

level   LightGBM (tweedie) on the total over the target weeks, one row per product.
shape   share of that total per target week (sums to 1), one of
        "category"  sales-weighted mean shape per (category, season_type);
        "params"    a 2-parameter curve  w**a * exp(-w / b)  (a: how fast it rises,
                    b: how slowly it decays; peak at week a*b). (a, b) are fitted
                    per training product by grid search and predicted with LightGBM;
        "cluster"   k shape patterns (k-means); a classifier predicts pattern
                    probabilities and the shape is their probability-weighted mix.

Shape models are weighted by product totals, matching WAPE.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ..data.schema import CATEGORICAL_ATTRS
from .base import Forecaster, wide

SHAPES = ("category", "params", "cluster")
A_GRID = np.linspace(0.0, 5.0, 51)
B_GRID = np.geomspace(0.5, 30.0, 40)


def gamma_curves(weeks, a, b) -> np.ndarray:
    """Curves w**a * exp(-w/b) for each (a, b) pair, normalised to sum 1 over `weeks`."""
    w = np.asarray(weeks, float)[None, :]
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[:, None]
    log_c = a * np.log(w) - w / b
    c = np.exp(log_c - log_c.max(axis=1, keepdims=True))
    return c / c.sum(axis=1, keepdims=True)


def fit_gamma_params(shares: np.ndarray, weeks, chunk: int = 512):
    """Least-squares (a, b) per row of `shares` by grid search. Returns (a, b) arrays."""
    aa, bb = np.meshgrid(A_GRID, B_GRID, indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    grid = gamma_curves(weeks, aa, bb)                         # (n_grid, n_weeks)
    best = np.empty(len(shares), dtype=int)
    for i in range(0, len(shares), chunk):
        s = shares[i:i + chunk]
        # ||s - g||^2 = ||s||^2 - 2 s.g + ||g||^2 ; drop the constant
        err = -2 * s @ grid.T + (grid ** 2).sum(axis=1)[None, :]
        best[i:i + chunk] = err.argmin(axis=1)
    return aa[best], bb[best]


class LevelShapeForecaster(Forecaster):
    def __init__(self, shape: str = "params", n_patterns: int = 5, n_estimators: int = 600,
                 learning_rate: float = 0.03, num_leaves: int = 31, seed: int = 0):
        if shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
        self.shape = shape
        self.n_patterns = n_patterns
        self.seed = seed
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, verbose=-1)
        self.name = f"level_shape_{shape}"

    # ---- features (one row per product) -----------------------------------
    def _features(self, products, observed, task) -> pd.DataFrame:
        p = products.set_index("product_id")
        X = pd.DataFrame(index=p.index)
        for c in CATEGORICAL_ATTRS:
            X[c] = pd.Categorical(p[c], categories=self.categories_[c])
        X["log_price"] = np.log(p["launch_price"])
        if task.n_obs:
            obs_weeks = list(range(1, task.n_obs + 1))
            o = wide(observed, obs_weeks).reindex(p.index).fillna(0.0)
            total = o.sum(axis=1)
            for w in obs_weeks:
                X[f"obs_w{w}"] = o[w]
                X[f"obs_share_w{w}"] = (o[w] / total.where(total > 0)).fillna(0.0)
            X["obs_sum"] = total
            X["obs_log_sum"] = np.log1p(total)
            so = observed.groupby("product_id")["stockout"].any().reindex(p.index)
            X["obs_stockout"] = so.fillna(False).astype(int)
        return X

    # ---- fit ------------------------------------------------------------------
    def fit(self, products, sales, task):
        self.categories_ = {c: sorted(products[c].unique()) for c in CATEGORICAL_ATTRS}
        self.weeks_ = task.target_weeks
        observed = sales[sales["week"] <= task.n_obs]
        X = self._features(products, observed, task)
        Y = wide(sales, self.weeks_).reindex(X.index).fillna(0.0).to_numpy()
        total = Y.sum(axis=1)

        self.level_ = lgb.LGBMRegressor(objective="tweedie", **self.params).fit(X, total)

        pos = total > 0
        Xs, shares, wts = X[pos], Y[pos] / total[pos, None], total[pos]
        self.global_shape_ = (Y[pos].sum(axis=0) / total[pos].sum())
        getattr(self, f"_fit_{self.shape}")(products.set_index("product_id").loc[Xs.index],
                                            Xs, shares, wts)
        return self

    def _fit_category(self, prod, Xs, shares, wts):
        keys = ["category", "season_type"]
        df = pd.DataFrame(shares * wts[:, None], index=Xs.index)
        df["_w"] = wts
        g = df.join(prod[keys]).groupby(keys).sum()
        self.cat_table_ = g.drop(columns="_w").div(g["_w"], axis=0)
        self.cat_keys_ = keys

    def _fit_params(self, prod, Xs, shares, wts):
        a, b = fit_gamma_params(shares, self.weeks_)
        self.a_model_ = lgb.LGBMRegressor(objective="regression", **self.params).fit(
            Xs, a, sample_weight=wts)
        self.b_model_ = lgb.LGBMRegressor(objective="regression", **self.params).fit(
            Xs, np.log(b), sample_weight=wts)

    def _fit_cluster(self, prod, Xs, shares, wts):
        km = KMeans(self.n_patterns, n_init=10, random_state=self.seed)
        labels = km.fit_predict(shares, sample_weight=wts)
        self.centroids_ = km.cluster_centers_ / km.cluster_centers_.sum(axis=1, keepdims=True)
        self.clf_ = lgb.LGBMClassifier(objective="multiclass", **self.params).fit(
            Xs, labels, sample_weight=wts)

    # ---- predict --------------------------------------------------------------
    def _shape_category(self, products, X):
        idx = pd.MultiIndex.from_frame(products.set_index("product_id").loc[X.index][self.cat_keys_])
        s = self.cat_table_.reindex(idx).to_numpy()
        missing = np.isnan(s).any(axis=1)
        s[missing] = self.global_shape_
        return s

    def _shape_params(self, products, X):
        a = np.clip(self.a_model_.predict(X), A_GRID[0], A_GRID[-1])
        b = np.exp(np.clip(self.b_model_.predict(X), np.log(B_GRID[0]), np.log(B_GRID[-1])))
        return gamma_curves(self.weeks_, a, b)

    def _shape_cluster(self, products, X):
        proba = self.clf_.predict_proba(X)
        full = np.zeros((len(X), self.n_patterns))
        full[:, self.clf_.classes_] = proba
        return full @ self.centroids_

    def predict(self, products, observed, task):
        X = self._features(products, observed, task)
        level = np.clip(self.level_.predict(X), 0, None)
        shape = getattr(self, f"_shape_{self.shape}")(products, X)
        yhat = level[:, None] * shape
        out = pd.DataFrame(yhat, index=X.index, columns=self.weeks_)
        out.columns.name = "week"
        out = out.stack().rename("yhat").reset_index()
        out["week"] = out["week"].astype(int)
        return out
