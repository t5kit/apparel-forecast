"""Order quantities from demand distributions (newsvendor) and their evaluation.

Single-period newsvendor for the initial buy of a new product:

    profit(Q, D) = p * min(Q, D) + s * max(Q - D, 0) - c * Q

with unit price p, unit cost c and salvage value s (what a leftover unit
recovers, e.g. through outlet / markdown). The profit-maximising order is the
critical-ratio quantile of demand:

    Q* = F^-1(r),   r = (p - c) / (p - s)

So the order is not the point forecast: it is a quantile chosen by costs, and an
under-forecasting mean is no reason to rescale anything.

Costs are given as fractions of each product's ``launch_price``, so results are
scale-free (VISUELLE prices are max-normalised).

Caveat for real data: actual "demand" is sales, which stockouts cap. Scoring
against sales understates lost sales of small orders, so real-data profit
favours under-ordering. The synthetic generator returns true demand to check this.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

QUANTILE_GRID = tuple(np.round(np.arange(0.05, 0.951, 0.05), 2))


@dataclass(frozen=True)
class Costs:
    """Unit cost and salvage value as fractions of the selling price."""
    name: str
    cost_rate: float
    salvage_rate: float = 0.0

    def __post_init__(self):
        if not 0 <= self.salvage_rate < self.cost_rate < 1:
            raise ValueError("need 0 <= salvage_rate < cost_rate < 1")

    @property
    def critical_ratio(self) -> float:
        return (1 - self.cost_rate) / (1 - self.salvage_rate)


# Illustrative scenarios (critical ratio 0.5 / 0.67 / 0.83).
SCENARIOS = (
    Costs("low_margin", cost_rate=0.6, salvage_rate=0.2),
    Costs("typical", cost_rate=0.4, salvage_rate=0.1),
    Costs("high_margin", cost_rate=0.25, salvage_rate=0.1),
)


def quantile_at(qtable: pd.DataFrame, r: float) -> pd.Series:
    """Per-row value at probability ``r`` from a table whose columns are probabilities.

    Linear interpolation between columns; flat beyond the outermost columns."""
    probs = np.asarray(qtable.columns, float)
    order = np.argsort(probs)
    probs, vals = probs[order], np.sort(qtable.to_numpy(float)[:, order], axis=1)
    if r <= probs[0]:
        out = vals[:, 0]
    elif r >= probs[-1]:
        out = vals[:, -1]
    else:
        j = int(np.searchsorted(probs, r))
        w = (r - probs[j - 1]) / (probs[j] - probs[j - 1])
        out = (1 - w) * vals[:, j - 1] + w * vals[:, j]
    return pd.Series(out, index=qtable.index, name="order")


def newsvendor_orders(qtable: pd.DataFrame, costs: Costs) -> pd.Series:
    """Rounded order per product: the critical-ratio quantile of total demand."""
    return quantile_at(qtable, costs.critical_ratio).clip(lower=0).round()


def evaluate_orders(orders: pd.Series, demand: pd.Series, price: pd.Series, costs: Costs) -> dict:
    """Score orders against realised demand (all Series indexed by product_id).

    profit_ratio   profit / perfect-foresight profit (order = demand); 1 is the ceiling
    lost_share     unmet demand / total demand
    leftover_share leftover units / total units ordered
    order_vs_demand  sum(orders) / sum(demand) - 1  (like Bias, for the buy)
    """
    idx = demand.index
    q = orders.reindex(idx).to_numpy(float)
    if np.isnan(q).any():
        raise ValueError("missing orders for some products")
    d = demand.to_numpy(float)
    p = price.reindex(idx).to_numpy(float)
    c, s = costs.cost_rate * p, costs.salvage_rate * p
    sold = np.minimum(q, d)
    left = np.maximum(q - d, 0)
    profit = (p * sold + s * left - c * q).sum()
    best = ((p - c) * d).sum()
    return {
        "profit_ratio": float(profit / max(best, 1e-9)),
        "lost_share": float((d - sold).sum() / max(d.sum(), 1e-9)),
        "leftover_share": float(left.sum() / max(q.sum(), 1e-9)),
        "order_vs_demand": float(q.sum() / max(d.sum(), 1e-9) - 1),
    }


def distribution_scores(qtable: pd.DataFrame, demand: pd.Series) -> dict:
    """Mean pinball loss over the grid (relative to mean demand, ~CRPS) and 80% coverage."""
    y = demand.to_numpy(float)
    Q = qtable.reindex(demand.index)
    losses = []
    for a in Q.columns:
        diff = y - Q[a].to_numpy(float)
        losses.append(np.mean(np.maximum(a * diff, (a - 1) * diff)))
    r = {"pinball_rel": float(np.mean(losses) / max(y.mean(), 1e-9))}
    probs = np.asarray(Q.columns, float)
    if np.isclose(probs, 0.1).any() and np.isclose(probs, 0.9).any():
        lo = Q.iloc[:, int(np.argmin(abs(probs - 0.1)))].to_numpy(float)
        hi = Q.iloc[:, int(np.argmin(abs(probs - 0.9)))].to_numpy(float)
        r["cover80"] = float(np.mean((y >= lo) & (y <= hi)))
    return r


# ------------------------------------------------------------- two-stage buy


def serve_weeks(stock: np.ndarray, demand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sell from ``stock`` (n,) against weekly ``demand`` (n, k).

    Returns (sold (n, k), stockout flags (n, k), stock left (n,))."""
    left = stock.astype(float).copy()
    sold = np.zeros_like(demand, dtype=float)
    out = np.zeros(demand.shape, dtype=bool)
    for w in range(demand.shape[1]):
        sold[:, w] = np.minimum(demand[:, w], left)
        left -= sold[:, w]
        out[:, w] = left <= 0
    return sold, out, left


def evaluate_two_stage(first: np.ndarray, second: np.ndarray, early: np.ndarray, late: np.ndarray,
                       price: np.ndarray, costs: Costs, reorder_premium: float = 0.1) -> dict:
    """Initial buy ``first`` serves the early weeks (``early``: n x k weekly demand); a
    reorder ``second`` arrives for the late period (``late``: n total demand). Reorder
    units cost ``reorder_premium`` more. Same scores as ``evaluate_orders``."""
    sold_e, _, left = serve_weeks(first, early)
    stock_late = left + second
    sold_l = np.minimum(late, stock_late)
    leftover = stock_late - sold_l
    c, s = costs.cost_rate * price, costs.salvage_rate * price
    sold = sold_e.sum(axis=1) + sold_l
    demand = early.sum(axis=1) + late
    bought = first + second
    profit = (price * sold + s * leftover - c * first - c * (1 + reorder_premium) * second).sum()
    best = ((price - c) * demand).sum()
    return {
        "profit_ratio": float(profit / max(best, 1e-9)),
        "lost_share": float((demand - sold).sum() / max(demand.sum(), 1e-9)),
        "leftover_share": float(leftover.sum() / max(bought.sum(), 1e-9)),
        "order_vs_demand": float(bought.sum() / max(demand.sum(), 1e-9) - 1),
        "first_share": float(first.sum() / max(bought.sum(), 1e-9)),
    }
