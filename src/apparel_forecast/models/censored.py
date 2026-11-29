"""Train any model on unconstrained (stockout-corrected) demand instead of raw sales.

    Unconstrained(LGBMForecaster())               # product-level stockout flags
    Unconstrained(model, source=(item_products, item_sales))   # VISUELLE 2.0

Only target weeks (> task.n_obs) of the *training* sales are replaced, so the
observed-weeks inputs stay as they will be at prediction time (censored).

With ``source`` (item-shop level data whose ``base_product_id`` is the product
id), stockouts are corrected per shop and then summed: at product level a
stockout in one shop does not mean the product's total was capped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Unconstrained:
    def __init__(self, inner, source: tuple[pd.DataFrame, pd.DataFrame] | None = None):
        self.inner, self.source = inner, source
        self.name = f"{inner.name}_unc"

    def __getattr__(self, attr):  # delegate predict / predict_quantiles / tasks ...
        if attr in ("inner", "source"):
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    def adjusted_sales(self, products, sales, task) -> pd.DataFrame:
        from ..censoring import unconstrain  # local: censoring imports models.base

        weeks = range(1, task.horizon + 1)
        if self.source is None:
            est = unconstrain(products, sales, weeks)
        else:
            ip, isales = self.source
            ip = ip[ip["base_product_id"].isin(products["product_id"])]
            e = unconstrain(ip, isales[isales["product_id"].isin(ip["product_id"])], weeks)
            tot = (e.merge(ip[["product_id", "base_product_id"]], on="product_id")
                   .groupby(["base_product_id", "week"])["sales"].sum())
            tot.index.names = ["product_id", "week"]
            est = sales.merge(tot.rename("_est").reset_index(), on=["product_id", "week"], how="left")
            est["sales"] = est.pop("_est").fillna(est["sales"])
        target = (est["week"] > task.n_obs).to_numpy()
        out = sales.copy()
        out["sales"] = np.where(target, est["sales"].to_numpy(), sales["sales"].to_numpy())
        return out

    def fit(self, products, sales, task):
        self.inner.fit(products, self.adjusted_sales(products, sales, task), task)
        return self
