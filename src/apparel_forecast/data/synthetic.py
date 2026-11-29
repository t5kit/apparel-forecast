"""Synthetic fast-fashion sales generator.

Produces data in the canonical schema with the properties that make apparel
forecasting hard:

* short product lifecycles (default 12 weeks) with a category-specific shape
* demand driven partly by attributes, partly by an unexplainable "hit/flop" factor
* seasonality interaction (coats sell in AW, not SS)
* markdowns triggered by slow sell-through, with price elasticity
* fixed initial buy, no replenishment -> observed sales are censored by stock

Because the true (uncensored) demand is known here, it is returned separately
so that censoring effects can be measured. Real datasets never have this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = {  # name: (base log-demand, SS effect, AW effect, curve shape a, curve scale b)
    "tshirt":  (3.4,  0.4, -0.4, 1.2, 3.0),
    "shirt":   (3.0,  0.1, -0.1, 1.5, 3.5),
    "dress":   (3.1,  0.3, -0.3, 1.8, 3.0),
    "skirt":   (2.8,  0.2, -0.2, 1.5, 3.0),
    "trousers":(3.0,  0.0,  0.0, 1.6, 4.0),
    "knit":    (2.9, -0.5,  0.5, 1.8, 3.5),
    "coat":    (2.6, -0.9,  0.9, 2.2, 3.5),
    "jacket":  (2.7, -0.3,  0.3, 2.0, 3.5),
    "shorts":  (2.9,  0.7, -0.7, 1.3, 2.5),
    "bag":     (2.5,  0.0,  0.0, 1.0, 5.0),
}
COLORS = {"black": 0.30, "white": 0.20, "navy": 0.10, "beige": 0.05, "grey": 0.0,
          "red": -0.10, "green": -0.20, "yellow": -0.30}
FABRICS = {"cotton": 0.10, "denim": 0.05, "viscose": 0.0, "polyester": -0.05,
           "wool": 0.0, "linen": -0.05}
FABRIC_SEASON = {("wool", "SS"): -0.6, ("wool", "AW"): 0.4,
                 ("linen", "SS"): 0.4, ("linen", "AW"): -0.6}
BASE_PRICE = {"tshirt": 15, "shirt": 30, "dress": 40, "skirt": 30, "trousers": 35,
              "knit": 35, "coat": 90, "jacket": 70, "shorts": 20, "bag": 30}


def _lifecycle(weeks, a, b):
    c = weeks ** a * np.exp(-weeks / b)
    return c / c.sum()


def generate(
    n_per_season: int = 800,
    seasons: tuple[str, ...] = ("SS17", "AW17", "SS18", "AW18", "SS19", "AW19"),
    horizon: int = 12,
    elasticity: float = -2.0,
    hit_sigma: float = 0.6,
    seed: int = 0,
):
    """Return (products, sales, true_demand) DataFrames."""
    rng = np.random.default_rng(seed)
    weeks = np.arange(1, horizon + 1, dtype=float)
    cats, cols, fabs = list(CATEGORIES), list(COLORS), list(FABRICS)

    prod_rows, sale_rows, demand_rows = [], [], []
    pid = 0
    for season in seasons:
        stype, year = season[:2], 2000 + int(season[2:])
        season_start = pd.Timestamp(year=year, month=2 if stype == "SS" else 8, day=1)
        for _ in range(n_per_season):
            cat = rng.choice(cats)
            color = rng.choice(cols)
            fabric = rng.choice(fabs)
            base, ss_eff, aw_eff, a, b = CATEGORIES[cat]

            log_level = (
                base
                + (ss_eff if stype == "SS" else aw_eff)
                + COLORS[color]
                + FABRICS[fabric]
                + FABRIC_SEASON.get((fabric, stype), 0.0)
                + 0.05 * (year - 2017)            # mild growth trend
                + rng.normal(0, hit_sigma)         # hit / flop, not explainable by attributes
            )
            total_demand_at_full_price = np.exp(log_level) * horizon
            curve = _lifecycle(weeks, a * rng.uniform(0.8, 1.2), b * rng.uniform(0.8, 1.2))

            launch_price = round(BASE_PRICE[cat] * rng.uniform(0.8, 1.3), 2)
            # Buyer's initial order: a noisy estimate of demand, so some items stock out.
            stock = float(np.round(total_demand_at_full_price * rng.lognormal(0.25, 0.35)))  # buyers order a safety margin
            release = season_start + pd.Timedelta(days=int(rng.integers(0, 60)))

            product_id = f"P{pid:05d}"
            pid += 1
            prod_rows.append(dict(
                product_id=product_id, category=cat, color=color, fabric=fabric,
                season=season, season_type=stype, year=year,
                release_date=release.date(), launch_price=launch_price,
            ))

            discount = 0.0
            sold_cum = 0.0
            initial_stock = stock
            for i, w in enumerate(weeks):
                # markdown policy: from week 6, if sell-through lags, cut price
                if w >= 6 and discount < 0.5:
                    sell_through = sold_cum / max(initial_stock, 1)
                    expected = curve[: i].sum()
                    if sell_through < 0.8 * expected:
                        discount = min(0.5, discount + rng.choice([0.2, 0.3]))
                price = launch_price * (1 - discount)
                lam = total_demand_at_full_price * curve[i] * (1 - discount) ** elasticity
                demand = float(rng.negative_binomial(5, 5 / (5 + lam))) if lam > 0 else 0.0
                sold = min(demand, stock)
                sale_rows.append(dict(
                    product_id=product_id, week=int(w), sales=sold, stock=stock,
                    price=round(price, 2), discount=discount, stockout=bool(demand > stock),
                ))
                demand_rows.append(dict(product_id=product_id, week=int(w), demand=demand))
                stock -= sold
                sold_cum += sold

    products = pd.DataFrame(prod_rows)
    sales = pd.DataFrame(sale_rows)
    demand = pd.DataFrame(demand_rows)
    return products, sales, demand
