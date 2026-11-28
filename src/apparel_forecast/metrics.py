"""Forecast accuracy metrics.

WAPE is the headline metric (scale-free, robust to many zero weeks, and the
standard in the VISUELLE papers). Bias tells you whether you'd over- or
under-buy. Pinball loss / coverage evaluate quantile forecasts, which is what
an order quantity decision actually needs.
"""
import numpy as np


def wape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9))


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def bias(y, yhat):
    """Positive = over-forecast (over-buy), negative = under-forecast."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float((yhat - y).sum() / max(y.sum(), 1e-9))


def pinball(y, q_pred, alpha):
    y, q = np.asarray(y, float), np.asarray(q_pred, float)
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def coverage(y, lo, hi):
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def total_wape(y_df, pred_df, ycol="sales"):
    """WAPE on per-product totals over the horizon (what a buyer orders)."""
    m = y_df.merge(pred_df, on=["product_id", "week"])
    g = m.groupby("product_id")[[ycol, "yhat"]].sum()
    return wape(g[ycol], g["yhat"])
