"""Distribution models for a product's *total* demand over the target weeks.

An order covers the whole selling period, and weekly quantiles do not add up to
quantiles of the total, so these models predict quantiles of the total directly.
All return a table: index product_id, columns = probabilities (``QUANTILE_GRID``).

PointTotal          degenerate distribution at a point forecaster's total
                    (order = point forecast, the naive policy).
CategoryTotalQuantiles  empirical quantiles of training totals in the same category.
LGBMTotalQuantiles  LightGBM quantile regression on log1p(total) with the features of
                    any LGBMForecaster (attributes, dates, image neighbours ...).
                    Quantiles are invariant to monotone transforms, so fitting on the
                    log scale and transforming back is exact for the true quantiles.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..ordering import QUANTILE_GRID
from ..tasks import Task
from .base import wide
from .gbm import LGBMForecaster

WIDE_GRID = (0.01, 0.02) + tuple(QUANTILE_GRID) + (0.98, 0.99)


def target_totals(sales: pd.DataFrame, task) -> pd.Series:
    return wide(sales, task.target_weeks).sum(axis=1)


class PointTotal:
    def __init__(self, forecaster, quantiles=QUANTILE_GRID):
        self.f, self.quantiles = forecaster, tuple(quantiles)
        self.name = f"point:{forecaster.name}"

    def fit(self, products, sales, task):
        self.f.fit(products, sales, task)
        return self

    def predict_quantiles(self, products, observed, task) -> pd.DataFrame:
        tot = self.f.predict(products, observed, task).groupby("product_id")["yhat"].sum()
        tot = tot.reindex(products["product_id"]).fillna(0.0)
        return pd.DataFrame({q: tot.to_numpy() for q in self.quantiles}, index=tot.index)


class CategoryTotalQuantiles:
    name = "category_quantiles"

    def __init__(self, quantiles=QUANTILE_GRID, min_count: int = 20):
        self.quantiles, self.min_count = tuple(quantiles), min_count

    def fit(self, products, sales, task):
        tot = target_totals(sales, task).reindex(products["product_id"]).fillna(0.0)
        df = pd.DataFrame({"category": products["category"].to_numpy(), "total": tot.to_numpy()})
        q = list(self.quantiles)
        self.global_ = df["total"].quantile(q).to_numpy()
        counts = df["category"].value_counts()
        keep = counts[counts >= self.min_count].index
        self.table_ = (df[df["category"].isin(keep)].groupby("category")["total"]
                       .quantile(q).unstack())
        return self

    def predict_quantiles(self, products, observed, task) -> pd.DataFrame:
        t = self.table_.reindex(products["category"].to_numpy())
        vals = np.where(t.isna().to_numpy(), self.global_[None, :], t.to_numpy())
        return pd.DataFrame(vals, index=products["product_id"].to_numpy(), columns=list(self.quantiles))


class LGBMTotalQuantiles:
    def __init__(self, base: LGBMForecaster | None = None, quantiles=QUANTILE_GRID,
                 n_estimators: int = 400, learning_rate: float = 0.03, num_leaves: int = 15,
                 min_child_samples: int = 20, seed: int = 0):
        self.base = base if base is not None else LGBMForecaster()
        self.quantiles = tuple(quantiles)
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=min_child_samples,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, verbose=-1)
        self.name = self.base.name.replace("lgbm", "lgbm_total_q", 1)
        for suffix in ("_tweedie", "_poisson", "_regression"):
            self.name = self.name.replace(suffix, "")

    @staticmethod
    def _row_task(task) -> Task:
        # one feature row per product (the "week" columns are then constant and dropped)
        return Task(task.name, task.n_obs, horizon=task.n_obs + 1)

    def _X(self, products, observed, task, train):
        X = self.base.features(products, observed, self._row_task(task), train=train)
        ids = X["product_id"]
        return ids, X.drop(columns=[c for c in ("product_id", "week") if c in X.columns])

    def fit(self, products, sales, task):
        self.base.prepare(products, sales, task)
        observed = sales[sales["week"] <= task.n_obs]
        ids, X = self._X(products, observed, task, train=True)
        y = np.log1p(ids.map(target_totals(sales, task)).fillna(0.0).to_numpy())
        self.models_ = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X, y)
                        for q in self.quantiles}
        return self

    def predict_quantiles(self, products, observed, task) -> pd.DataFrame:
        ids, X = self._X(products, observed, task, train=False)
        P = np.column_stack([self.models_[q].predict(X) for q in self.quantiles])
        P = np.sort(np.expm1(np.clip(P, 0, None)), axis=1)  # fix quantile crossing
        return pd.DataFrame(P, index=ids.to_numpy(), columns=list(self.quantiles))


class Recalibrated:
    """Quantile recalibration on past seasons (probability levels, not values, are remapped).

    The last ``n_cal_seasons`` training seasons are each predicted by a fresh model
    trained only on strictly earlier seasons. For every nominal level a we measure the
    share of products whose actual total fell at or below the predicted a-quantile.
    At prediction time the level that achieved probability t in the past is used for t.
    Example: if past q80s were exceeded by 35% of products, t = 0.80 maps to a higher
    nominal level. Levels outside the inner model's grid are clamped to its ends, so give
    the inner model a wide grid (``WIDE_GRID``).
    """

    def __init__(self, make_inner, n_cal_seasons: int = 2, quantiles=QUANTILE_GRID):
        self.make_inner, self.n_cal, self.quantiles = make_inner, n_cal_seasons, tuple(quantiles)
        self.name = f"{make_inner().name}_cal"

    def fit(self, products, sales, task):
        from ..tasks import season_order

        order = season_order(products)
        cal = [s for s in order[-self.n_cal:] if order.index(s) >= 1]
        tot = target_totals(sales, task)
        hits, n = None, 0
        for s in cal:
            past = products["season"].isin(order[:order.index(s)])
            now = products["season"] == s
            trp, tep = products[past], products[now]
            m = self.make_inner().fit(trp, sales[sales["product_id"].isin(trp["product_id"])], task)
            obs = sales[sales["product_id"].isin(tep["product_id"]) & (sales["week"] <= task.n_obs)]
            Q = m.predict_quantiles(tep, obs, task)
            y = tot.reindex(Q.index).fillna(0.0).to_numpy()[:, None]
            h = (y <= Q.to_numpy()).sum(axis=0)
            hits = h if hits is None else hits + h
            n += len(Q)
        self.levels_ = np.asarray(Q.columns, float) if cal else None
        self.achieved_ = np.maximum.accumulate(hits / n) if cal else None
        self.inner_ = self.make_inner().fit(products, sales, task)
        return self

    def nominal_level(self, t: float) -> float:
        if self.achieved_ is None:
            return t
        a, lv = self.achieved_, self.levels_
        if t <= a[0]:
            return float(lv[0])
        if t >= a[-1]:
            return float(lv[-1])
        return float(np.interp(t, a, lv))

    def predict_quantiles(self, products, observed, task) -> pd.DataFrame:
        from ..ordering import quantile_at

        Q = self.inner_.predict_quantiles(products, observed, task)
        return pd.DataFrame({t: quantile_at(Q, self.nominal_level(t)).to_numpy() for t in self.quantiles},
                            index=Q.index)
