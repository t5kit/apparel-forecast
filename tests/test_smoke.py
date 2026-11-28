import numpy as np

from apparel_forecast.backtest import run
from apparel_forecast.data import validate
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import CategoryCurve, GlobalCurve, KNNAttributes, LGBMForecaster, Naive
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
    for task in (NEW_PRODUCT, SO_FORE):
        res = run(products, sales, task, models, demand=demand)
        assert len(res) > 0
        assert np.isfinite(res["WAPE"]).all()
