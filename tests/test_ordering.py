import numpy as np
import pandas as pd
import pytest

from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import CategoryCurve, CategoryTotalQuantiles, LGBMForecaster, LGBMTotalQuantiles, PointTotal
from apparel_forecast.ordering import (Costs, QUANTILE_GRID, distribution_scores, evaluate_orders, newsvendor_orders,
                                       quantile_at)
from apparel_forecast.tasks import NEW_PRODUCT, make_folds


def test_critical_ratio_and_validation():
    assert Costs("x", cost_rate=0.4, salvage_rate=0.1).critical_ratio == pytest.approx(0.6 / 0.9)
    with pytest.raises(ValueError):
        Costs("bad", cost_rate=0.2, salvage_rate=0.3)


def test_quantile_interpolation_and_clamping():
    q = pd.DataFrame({0.1: [10.0], 0.5: [20.0], 0.9: [40.0]}, index=["a"])
    assert quantile_at(q, 0.5)["a"] == 20.0
    assert quantile_at(q, 0.7)["a"] == pytest.approx(30.0)
    assert quantile_at(q, 0.01)["a"] == 10.0 and quantile_at(q, 0.99)["a"] == 40.0


def test_evaluate_orders_perfect_and_hand_computed():
    d = pd.Series([10.0, 20.0], index=["a", "b"])
    p = pd.Series([1.0, 1.0], index=["a", "b"])
    c = Costs("t", cost_rate=0.5, salvage_rate=0.1)
    perfect = evaluate_orders(d, d, p, c)
    assert perfect["profit_ratio"] == pytest.approx(1.0) and perfect["lost_share"] == 0
    r = evaluate_orders(pd.Series([15.0, 15.0], index=["a", "b"]), d, p, c)
    # a: sell 10, 5 left -> 10 + 0.5 - 7.5 = 3.0 ; b: sell 15 -> 15 - 7.5 = 7.5 ; best = 15
    assert r["profit_ratio"] == pytest.approx(10.5 / 15)
    assert r["lost_share"] == pytest.approx(5 / 30) and r["leftover_share"] == pytest.approx(5 / 30)


def test_newsvendor_beats_wrong_quantile_on_known_distribution():
    rng = np.random.default_rng(0)
    n = 4000
    d = pd.Series(rng.lognormal(3, 0.8, n), index=range(n))
    from scipy.stats import lognorm
    qt = pd.DataFrame({a: np.full(n, lognorm.ppf(a, 0.8, scale=np.exp(3))) for a in QUANTILE_GRID})
    c = Costs("t", cost_rate=0.3, salvage_rate=0.0)  # ratio 0.7
    p = pd.Series(1.0, index=d.index)
    best = evaluate_orders(newsvendor_orders(qt, c), d, p, c)["profit_ratio"]
    for a in (0.3, 0.95):
        worse = evaluate_orders(quantile_at(qt, a), d, p, c)["profit_ratio"]
        assert best > worse
    assert distribution_scores(qt, d)["cover80"] == pytest.approx(0.8, abs=0.03)


@pytest.mark.parametrize("make", [
    lambda: PointTotal(CategoryCurve()),
    lambda: CategoryTotalQuantiles(),
    lambda: LGBMTotalQuantiles(LGBMForecaster(date_features=True), n_estimators=50),
])
def test_total_distribution_models_shape(make):
    products, sales, _ = generate(n_per_season=120, seed=1)
    fold = make_folds(products, sales, NEW_PRODUCT)[-1]
    m = make().fit(fold.train_products, fold.train_sales, NEW_PRODUCT)
    Q = m.predict_quantiles(fold.test_products, fold.test_observed, NEW_PRODUCT)
    assert set(Q.index) == set(fold.test_products["product_id"])
    assert list(Q.columns) == list(QUANTILE_GRID)
    assert (Q.to_numpy() >= 0).all() and (np.diff(Q.to_numpy(), axis=1) >= -1e-9).all()


def test_recalibration_widens_too_narrow_intervals():
    from apparel_forecast.models import Recalibrated
    from apparel_forecast.models.total_quantile import WIDE_GRID

    class Narrow(CategoryTotalQuantiles):  # squeeze the category distribution toward its median
        name = "narrow"

        def predict_quantiles(self, products, observed, task):
            Q = super().predict_quantiles(products, observed, task)
            med = Q[0.5].to_numpy()[:, None]
            return pd.DataFrame(med + 0.3 * (Q.to_numpy() - med), index=Q.index, columns=Q.columns)

    products, sales, _ = generate(n_per_season=200, seed=2)
    fold = make_folds(products, sales, NEW_PRODUCT)[-1]
    y = fold.test_target.groupby("product_id")["sales"].sum()
    raw = Narrow(quantiles=WIDE_GRID).fit(fold.train_products, fold.train_sales, NEW_PRODUCT)
    cal = Recalibrated(lambda: Narrow(quantiles=WIDE_GRID)).fit(fold.train_products, fold.train_sales, NEW_PRODUCT)
    cov_raw = distribution_scores(raw.predict_quantiles(fold.test_products, None, NEW_PRODUCT)[[0.1, 0.9]], y)
    Qc = cal.predict_quantiles(fold.test_products, None, NEW_PRODUCT)
    assert list(Qc.columns) == list(QUANTILE_GRID) and cal.name == "narrow_cal"
    assert distribution_scores(Qc, y)["cover80"] > cov_raw["cover80"] + 0.1


def test_two_stage_hand_computed_and_reorder_helps_hits():
    from apparel_forecast.ordering import evaluate_two_stage, serve_weeks
    sold, out, left = serve_weeks(np.array([5.0]), np.array([[3.0, 4.0]]))
    assert sold.tolist() == [[3.0, 2.0]] and out.tolist() == [[False, True]] and left.tolist() == [0.0]
    c = Costs("t", cost_rate=0.5, salvage_rate=0.0)
    early, late, p = np.array([[3.0, 4.0]]), np.array([20.0]), np.array([1.0])
    # first 5 (sell 5), reorder 20 at cost 0.55 -> sell 20: 25 - 2.5 - 11 = 11.5 ; best = 0.5 * 27
    r = evaluate_two_stage(np.array([5.0]), np.array([20.0]), early, late, p, c, reorder_premium=0.1)
    assert r["profit_ratio"] == pytest.approx(11.5 / 13.5)
    no_reorder = evaluate_two_stage(np.array([5.0]), np.array([0.0]), early, late, p, c)
    assert r["profit_ratio"] > no_reorder["profit_ratio"]
