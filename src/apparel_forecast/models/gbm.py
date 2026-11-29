"""Global gradient-boosting model (one model for all products and weeks).

One training row per (product, target week). Features:
    attributes (categorical), log launch price, planned attributes if present
    (log n_shops), week index,
    and for so_fore: observed sales in weeks 1..n_obs (+ their sum, stockout flag).

`quantiles=(0.1, 0.5, 0.9)` trains one model per quantile so the output can
feed an order-quantity / newsvendor decision later. The point forecast `yhat`
then comes from an extra mean model (`objective`, default tweedie), because
the median is not the point forecast: it is biased low for skewed sales.
`point="q50"` restores the old median behaviour for comparison only.

Options:
    date_features     release month / ISO week, and the calendar ISO week of each
                      target week (release + w-1 weeks), to catch holidays and sale
                      periods. All derived from the release date, known before launch.
    recency_halflife  weight training products by 0.5 ** (seasons_ago / halflife),
                      so recent seasons count more (trees cannot extrapolate trends).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data.schema import CATEGORICAL_ATTRS, OPTIONAL_PLANNED_ATTRS
from .base import Forecaster, wide


class LGBMForecaster(Forecaster):
    def __init__(self, objective: str = "tweedie", quantiles=None, n_estimators: int = 600,
                 learning_rate: float = 0.03, num_leaves: int = 31, seed: int = 0,
                 point: str = "mean", date_features: bool = False,
                 recency_halflife: float | None = None):
        if point not in ("mean", "q50"):
            raise ValueError(f"point must be 'mean' or 'q50', got {point!r}")
        self.objective = objective
        self.quantiles = tuple(quantiles) if quantiles else None
        self.point = point
        self.date_features = date_features
        self.recency_halflife = recency_halflife
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, verbose=-1)
        if not self.quantiles:
            self.name = f"lgbm_{objective}"
        else:
            self.name = "lgbm_quantile" if point == "mean" else "lgbm_quantile_p50"
        if recency_halflife:
            self.name += "_recency"
        if date_features:
            self.name += "_date"
        if point == "q50" and self.quantiles and 0.5 not in self.quantiles:
            raise ValueError("point='q50' needs 0.5 in quantiles")

    # ---- features -------------------------------------------------------
    def _features(self, products, observed, task):
        p = products.set_index("product_id")
        base = pd.DataFrame(index=p.index)
        for c in CATEGORICAL_ATTRS:
            base[c] = pd.Categorical(p[c], categories=self.categories_[c])
        base["log_price"] = np.log(p["launch_price"])
        for c in OPTIONAL_PLANNED_ATTRS:
            if c in p.columns:
                base[f"log_{c}"] = np.log1p(p[c].astype(float))
        if task.n_obs:
            obs_weeks = list(range(1, task.n_obs + 1))
            o = wide(observed, obs_weeks).reindex(p.index).fillna(0.0)
            for w in obs_weeks:
                base[f"obs_w{w}"] = o[w]
            base["obs_sum"] = o.sum(axis=1)
            base["obs_log_sum"] = np.log1p(base["obs_sum"])
            so = observed.groupby("product_id")["stockout"].any().reindex(p.index)
            base["obs_stockout"] = so.fillna(False).astype(int)
        release = pd.to_datetime(p["release_date"])
        if self.date_features:
            base["release_month"] = release.dt.month.to_numpy()
            base["release_woy"] = release.dt.isocalendar().week.astype(int).to_numpy()
        rows = []
        for w in task.target_weeks:
            f = base.copy()
            f["week"] = w
            if self.date_features:
                f["calendar_woy"] = (release + pd.to_timedelta(7 * (w - 1), unit="D")
                                     ).dt.isocalendar().week.astype(int).to_numpy()
            rows.append(f)
        X = pd.concat(rows)
        return X.reset_index()

    # ---- api ------------------------------------------------------------
    def prepare(self, products, sales, task):
        """Fit the feature preprocessing only (no model). Lets other models reuse the features."""
        self.categories_ = {c: sorted(products[c].unique()) for c in CATEGORICAL_ATTRS}
        return self

    def features(self, products, observed, task, train: bool = False) -> pd.DataFrame:
        """Feature rows (one per product x target week); call ``prepare`` first.

        ``train`` marks rows of training products (subclasses may build them differently)."""
        return self._features(products, observed, task)

    def fit(self, products, sales, task):
        self.prepare(products, sales, task)
        observed = sales[sales["week"] <= task.n_obs]
        X = self.features(products, observed, task, train=True)
        y = X[["product_id", "week"]].merge(
            sales[["product_id", "week", "sales"]], on=["product_id", "week"], how="left"
        )["sales"].fillna(0.0).to_numpy()
        Xf = X.drop(columns=["product_id"])
        fit_kw = {}
        if self.recency_halflife:
            p = products.set_index("product_id")
            ords = p["year"] * 2 + (p["season_type"] == "AW").astype(int)
            w = 0.5 ** ((ords.max() - ords) / self.recency_halflife)
            fit_kw["sample_weight"] = X["product_id"].map(w).to_numpy()
        self.models_ = {}
        if self.quantiles:
            self.models_ = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(Xf, y, **fit_kw)
                            for q in self.quantiles}
        if not self.quantiles or self.point == "mean":
            self.models_["mean"] = lgb.LGBMRegressor(objective=self.objective, **self.params).fit(Xf, y, **fit_kw)
        return self

    def predict(self, products, observed, task):
        X = self.features(products, observed, task)
        out = X[["product_id", "week"]].copy()
        Xf = X.drop(columns=["product_id"])
        if self.quantiles:
            preds = np.column_stack([np.clip(self.models_[q].predict(Xf), 0, None) for q in self.quantiles])
            preds.sort(axis=1)  # fix quantile crossing
            for i, q in enumerate(self.quantiles):
                out[f"q{int(q * 100)}"] = preds[:, i]
        if self.quantiles and self.point == "q50":
            out["yhat"] = out["q50"]
        else:
            out["yhat"] = np.clip(self.models_["mean"].predict(Xf), 0, None)
        return out
