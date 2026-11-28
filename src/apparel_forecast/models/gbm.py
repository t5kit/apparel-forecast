"""Global gradient-boosting model (one model for all products and weeks).

One training row per (product, target week). Features:
    attributes (categorical), log launch price, week index,
    and for so_fore: observed sales in weeks 1..n_obs (+ their sum, stockout flag).

`quantiles=(0.1, 0.5, 0.9)` trains one model per quantile so the output can
feed an order-quantity / newsvendor decision later.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data.schema import CATEGORICAL_ATTRS
from .base import Forecaster, wide


class LGBMForecaster(Forecaster):
    def __init__(self, objective: str = "tweedie", quantiles=None, n_estimators: int = 600,
                 learning_rate: float = 0.03, num_leaves: int = 31, seed: int = 0):
        self.objective = objective
        self.quantiles = tuple(quantiles) if quantiles else None
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, verbose=-1)
        self.name = "lgbm_quantile" if self.quantiles else f"lgbm_{objective}"

    # ---- features -------------------------------------------------------
    def _features(self, products, observed, task):
        p = products.set_index("product_id")
        base = pd.DataFrame(index=p.index)
        for c in CATEGORICAL_ATTRS:
            base[c] = pd.Categorical(p[c], categories=self.categories_[c])
        base["log_price"] = np.log(p["launch_price"])
        if task.n_obs:
            obs_weeks = list(range(1, task.n_obs + 1))
            o = wide(observed, obs_weeks).reindex(p.index).fillna(0.0)
            for w in obs_weeks:
                base[f"obs_w{w}"] = o[w]
            base["obs_sum"] = o.sum(axis=1)
            base["obs_log_sum"] = np.log1p(base["obs_sum"])
            so = observed.groupby("product_id")["stockout"].any().reindex(p.index)
            base["obs_stockout"] = so.fillna(False).astype(int)
        rows = []
        for w in task.target_weeks:
            f = base.copy()
            f["week"] = w
            rows.append(f)
        X = pd.concat(rows)
        return X.reset_index()

    # ---- api ------------------------------------------------------------
    def fit(self, products, sales, task):
        self.categories_ = {c: sorted(products[c].unique()) for c in CATEGORICAL_ATTRS}
        observed = sales[sales["week"] <= task.n_obs]
        X = self._features(products, observed, task)
        y = X[["product_id", "week"]].merge(
            sales[["product_id", "week", "sales"]], on=["product_id", "week"], how="left"
        )["sales"].fillna(0.0).to_numpy()
        Xf = X.drop(columns=["product_id"])
        if self.quantiles:
            self.models_ = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(Xf, y)
                            for q in self.quantiles}
        else:
            self.models_ = {"mean": lgb.LGBMRegressor(objective=self.objective, **self.params).fit(Xf, y)}
        return self

    def predict(self, products, observed, task):
        X = self._features(products, observed, task)
        out = X[["product_id", "week"]].copy()
        Xf = X.drop(columns=["product_id"])
        if self.quantiles:
            preds = np.column_stack([np.clip(self.models_[q].predict(Xf), 0, None) for q in self.quantiles])
            preds.sort(axis=1)  # fix quantile crossing
            for i, q in enumerate(self.quantiles):
                out[f"q{int(q * 100)}"] = preds[:, i]
            out["yhat"] = out["q50"] if 0.5 in self.quantiles else preds.mean(axis=1)
        else:
            out["yhat"] = np.clip(self.models_["mean"].predict(Xf), 0, None)
        return out
