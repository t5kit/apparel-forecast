import numpy as np
import pandas as pd

from apparel_forecast.censoring import unconstrain
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import CategoryCurve, Unconstrained
from apparel_forecast.tasks import NEW_PRODUCT, SO_FORE, make_folds

WEEKS = range(1, 13)


def test_unconstrain_moves_sales_toward_true_demand():
    p, s, d = generate(n_per_season=150, seed=3)
    u = unconstrain(p, s, WEEKS).merge(d, on=["product_id", "week"])
    raw = abs(u["sales_observed"].sum() / u["demand"].sum() - 1)
    est = abs(u["sales"].sum() / u["demand"].sum() - 1)
    assert est < raw / 2
    clean = ~u["stockout"]
    assert (u.loc[clean, "sales"] == u.loc[clean, "sales_observed"]).all()
    assert (u["sales"] >= u["sales_observed"]).all()


def _toy():
    # category "a": three clean products with a flat profile, one that sells out in week 3
    weeks = list(range(1, 5))
    rows = []
    for i in range(3):
        rows += [dict(product_id=f"c{i}", week=w, sales=10.0, stockout=False) for w in weeks]
    rows += [dict(product_id="x", week=1, sales=20.0, stockout=False),
             dict(product_id="x", week=2, sales=20.0, stockout=False),
             dict(product_id="x", week=3, sales=5.0, stockout=True),
             dict(product_id="x", week=4, sales=0.0, stockout=True)]
    products = pd.DataFrame({"product_id": ["c0", "c1", "c2", "x"], "category": "a"})
    return products, pd.DataFrame(rows), weeks


def test_unconstrain_hand_computed():
    products, sales, weeks = _toy()
    u = unconstrain(products, sales, weeks, min_products=1).set_index(["product_id", "week"])["sales"]
    # flat shape 0.25/week; level from weeks 1-2 = 40 / 0.5 = 80 -> 20 per week
    assert u[("x", 3)] == 20.0 and u[("x", 4)] == 20.0 and u[("x", 1)] == 20.0
    assert u[("c0", 2)] == 10.0


def test_wrapper_only_touches_training_target_weeks():
    p, s, _ = generate(n_per_season=100, seed=4)
    fold = make_folds(p, s, SO_FORE)[-1]
    w = Unconstrained(CategoryCurve())
    adj = w.adjusted_sales(fold.train_products, fold.train_sales, SO_FORE)
    obs = adj["week"] <= SO_FORE.n_obs
    assert (adj.loc[obs, "sales"].to_numpy() == fold.train_sales.loc[obs, "sales"].to_numpy()).all()
    assert adj["sales"].sum() > fold.train_sales["sales"].sum()
    w.fit(fold.train_products, fold.train_sales, NEW_PRODUCT)
    pred = w.predict(fold.test_products, fold.test_observed, NEW_PRODUCT)
    assert w.name == "category_curve_unc" and len(pred) == len(fold.test_products) * 12


def test_wrapper_item_shop_source_sums_per_shop_estimates():
    products, sales, weeks = _toy()
    # two "shops" of base product B: shop x sells out, shop c0 does not
    ip = pd.DataFrame({"product_id": ["c0", "c1", "c2", "x"], "base_product_id": ["B", "C1", "C2", "B"],
                       "category": "a"})
    prod = pd.DataFrame({"product_id": ["B", "C1", "C2"], "category": "a"})
    agg = (sales.merge(ip[["product_id", "base_product_id"]]).groupby(["base_product_id", "week"])
           .agg(sales=("sales", "sum"), stockout=("stockout", "any")).reset_index()
           .rename(columns={"base_product_id": "product_id"}))
    task = NEW_PRODUCT.__class__("new_product", 0, horizon=4)
    import apparel_forecast.censoring as C
    old = C.unconstrain
    C.unconstrain = lambda pr, sl, wk: old(pr, sl, wk, min_products=1)
    try:
        adj = Unconstrained(CategoryCurve(), source=(ip, sales)).adjusted_sales(prod, agg, task)
    finally:
        C.unconstrain = old
    b = adj[adj["product_id"] == "B"].set_index("week")["sales"]
    assert np.allclose(b.to_numpy(), [30.0, 30.0, 30.0, 30.0])  # shop c0 (10) + shop x estimate (20)
