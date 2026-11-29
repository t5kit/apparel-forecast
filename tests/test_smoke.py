import numpy as np

from apparel_forecast.backtest import run
from apparel_forecast.data import validate
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import (CategoryCurve, GlobalCurve, KNNAttributes, LevelShapeForecaster,
                                     LGBMForecaster, Naive)
from apparel_forecast.models.level_shape import fit_gamma_params, gamma_curves
from apparel_forecast.tasks import NEW_PRODUCT, SO_FORE, make_folds


def _data():
    return generate(n_per_season=60, seed=1)


def test_schema_and_censoring():
    products, sales, demand = _data()
    validate(products, sales)
    m = sales.merge(demand, on=["product_id", "week"])
    assert (m["sales"] <= m["demand"]).all()          # sales never exceed demand
    assert (m["sales"] <= m["stock"]).all()           # nor stock on hand
    assert m["stockout"].any()                        # some censoring happens


def test_folds_have_no_future_leak():
    products, sales, _ = _data()
    for f in make_folds(products, sales, SO_FORE):
        assert f.test_season not in set(f.train_products["season"])
        assert f.test_observed["week"].max() <= SO_FORE.n_obs
        assert f.test_target["week"].min() == SO_FORE.n_obs + 1


def test_all_models_run():
    products, sales, demand = _data()
    models = [GlobalCurve, CategoryCurve, KNNAttributes, Naive,
              lambda: LGBMForecaster(n_estimators=30),
              lambda: LGBMForecaster(quantiles=(0.1, 0.5, 0.9), n_estimators=30)]
    models += [lambda s=s: LevelShapeForecaster(shape=s, n_estimators=30)
               for s in ("category", "params", "cluster")]
    for task in (NEW_PRODUCT, SO_FORE):
        res = run(products, sales, task, models, demand=demand)
        assert len(res) > 0
        assert np.isfinite(res["WAPE"]).all()


def test_quantile_model_point_forecast_is_not_median():
    products, sales, _ = _data()
    task = NEW_PRODUCT
    folds = make_folds(products, sales, task)
    f = folds[0]
    m = LGBMForecaster(quantiles=(0.1, 0.5, 0.9), n_estimators=30).fit(f.train_products, f.train_sales, task)
    out = m.predict(f.test_products, f.test_observed, task)
    assert not np.allclose(out["yhat"], out["q50"])
    p50 = LGBMForecaster(quantiles=(0.1, 0.5, 0.9), n_estimators=30, point="q50")
    out50 = p50.fit(f.train_products, f.train_sales, task).predict(f.test_products, f.test_observed, task)
    assert np.allclose(out50["yhat"], out50["q50"]) and p50.name == "lgbm_quantile_p50"


def test_gamma_grid_recovers_parameters():
    weeks = list(range(1, 13))
    true = gamma_curves(weeks, [1.5, 3.0], [3.0, 1.2])
    a, b = fit_gamma_params(true, weeks)
    assert np.allclose(a, [1.5, 3.0], atol=0.11)
    assert np.allclose(gamma_curves(weeks, a, b), true, atol=0.01)


def test_level_shape_output_is_level_times_shape():
    products, sales, _ = _data()
    for task in (NEW_PRODUCT, SO_FORE):
        f = make_folds(products, sales, task)[0]
        for shape in ("category", "params", "cluster"):
            m = LevelShapeForecaster(shape=shape, n_estimators=30).fit(f.train_products, f.train_sales, task)
            out = m.predict(f.test_products, f.test_observed, task)
            assert set(out["week"]) == set(task.target_weeks)
            assert len(out) == len(f.test_products) * len(task.target_weeks)
            assert (out["yhat"] >= 0).all() and np.isfinite(out["yhat"]).all()
            level = np.clip(m.level_.predict(m._features(f.test_products, f.test_observed, task)), 0, None)
            assert np.allclose(out.groupby("product_id", sort=False)["yhat"].sum().to_numpy(), level)


def test_lgbm_uses_planned_n_shops_when_present():
    products, sales, _ = _data()
    products = products.assign(n_shops=np.arange(len(products)) % 7 + 1)
    m = LGBMForecaster(n_estimators=10).fit(products, sales, NEW_PRODUCT)
    X = m._features(products, sales[sales["week"] <= 0], NEW_PRODUCT)
    assert "log_n_shops" in X.columns


def test_lgbm_date_features_and_recency_weights():
    products, sales, _ = _data()
    f = make_folds(products, sales, NEW_PRODUCT)[0]
    m = LGBMForecaster(n_estimators=10, date_features=True, recency_halflife=2.0)
    assert m.name == "lgbm_tweedie_recency_date"
    m.fit(f.train_products, f.train_sales, NEW_PRODUCT)
    X = m._features(f.test_products, f.test_observed, NEW_PRODUCT)
    assert {"release_month", "release_woy", "calendar_woy"} <= set(X.columns)
    assert X["calendar_woy"].between(1, 53).all()
    # calendar week moves with the target week
    one = X[X["product_id"] == X["product_id"].iloc[0]].sort_values("week")
    assert one["calendar_woy"].nunique() > 1
    out = m.predict(f.test_products, f.test_observed, NEW_PRODUCT)
    assert np.isfinite(out["yhat"]).all()
