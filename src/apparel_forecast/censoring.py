"""Demand unconstraining: estimate the demand hidden by stockouts.

Sales in a stockout week are a lower bound of demand (the shelf was empty).
Training on raw sales therefore teaches models to under-forecast. Here every
stockout week is replaced by an estimate of what would have sold:

    est_w = max(sales_w, level * shape_w)

shape    mean weekly profile (sums to 1 over the horizon) of products in the same
         category that never stocked out (global profile if the category is small)
level    the product's own scale, from its weeks *before* the first stockout:
         sum(sales) / sum(shape) over those weeks. If there are no such weeks (sold
         out in week 1) the first stockout week is included, which is a lower bound.

Non-stockout weeks are left unchanged. The estimate uses only the product's own
sales and profiles from the given (training) products, so applying it to a
training fold never looks at test data. Synthetic data returns true demand, so
the estimate can be checked there (see tests).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models.base import wide

MIN_SHAPE_MASS = 0.05  # below this share of the profile, a level estimate is too noisy


def category_shapes(products: pd.DataFrame, sales: pd.DataFrame, weeks,
                    min_products: int = 20) -> tuple[pd.DataFrame, np.ndarray]:
    """(category x week profiles, global profile) from products without any stockout."""
    weeks = list(weeks)
    S = wide(sales, weeks)
    O = wide(sales.assign(so=sales["stockout"].astype(float)), weeks, col="so") > 0
    clean = S[~O.any(axis=1) & (S.sum(axis=1) > 0)]
    if clean.empty:
        clean = S[S.sum(axis=1) > 0]
    share = clean.div(clean.sum(axis=1), axis=0)
    glob = share.mean(axis=0).to_numpy()
    cat = products.set_index("product_id")["category"].reindex(share.index)
    counts = cat.value_counts()
    big = counts[counts >= min_products].index
    per_cat = share[cat.isin(big).to_numpy()].groupby(cat[cat.isin(big)]).mean()
    return per_cat, glob / glob.sum()


def unconstrain(products: pd.DataFrame, sales: pd.DataFrame, weeks,
                min_products: int = 20) -> pd.DataFrame:
    """Copy of ``sales`` whose stockout weeks (within ``weeks``) hold estimated demand.

    The original values are kept in ``sales_observed``."""
    out = sales.copy()
    out["sales_observed"] = out["sales"]
    if "stockout" not in sales.columns or not sales["stockout"].any():
        return out
    weeks = list(weeks)
    per_cat, glob = category_shapes(products, sales, weeks, min_products)
    S = wide(sales, weeks)
    O = (wide(sales.assign(so=sales["stockout"].astype(float)), weeks, col="so") > 0).to_numpy()
    hit = O.any(axis=1)
    if not hit.any():
        return out

    cat = products.set_index("product_id")["category"].reindex(S.index)
    shape = per_cat.reindex(cat.to_numpy()).to_numpy()
    shape = np.where(np.isnan(shape), glob[None, :], shape)
    shape = shape / shape.sum(axis=1, keepdims=True)

    s = S.to_numpy(float)
    first = np.where(hit, O.argmax(axis=1), len(weeks))
    col = np.arange(len(weeks))[None, :]
    before = col < first[:, None]
    mass = (shape * before).sum(axis=1)
    use = np.where((mass >= MIN_SHAPE_MASS)[:, None], before, col <= first[:, None])
    level = (s * use).sum(axis=1) / np.maximum((shape * use).sum(axis=1), 1e-9)
    est = np.where(O, np.maximum(s, level[:, None] * shape), s)

    new = pd.DataFrame(est, index=S.index, columns=weeks).stack().rename("_est")
    new.index.names = ["product_id", "week"]
    out = out.merge(new.reset_index(), on=["product_id", "week"], how="left")
    out["sales"] = out["_est"].fillna(out["sales"])
    return out.drop(columns="_est")
