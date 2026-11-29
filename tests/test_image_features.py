"""Image-feature tests with synthetic embeddings (no images, no torch needed)."""
import numpy as np
import pandas as pd

from apparel_forecast.backtest import run
from apparel_forecast.data.synthetic import generate
from apparel_forecast.features.image import ImageNeighborFeatures, load_embeddings, save_embeddings
from apparel_forecast.models import CategoryCurve, KNNImage, LGBMImageForecaster
from apparel_forecast.tasks import NEW_PRODUCT, SO_FORE, make_folds


def _data(dim=16):
    products, sales, demand = generate(n_per_season=60, seed=2)
    rng = np.random.default_rng(0)
    # embeddings correlated with category, so "visually similar" means something
    cats = {c: rng.normal(size=dim) for c in products["category"].unique()}
    E = np.vstack([cats[c] + 0.5 * rng.normal(size=dim) for c in products["category"]])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    emb = pd.DataFrame(E, index=products["product_id"].astype(str),
                       columns=[f"emb_{i}" for i in range(dim)])
    return products, sales, demand, emb


def test_save_load_roundtrip(tmp_path):
    *_, emb = _data()
    save_embeddings(emb, tmp_path / "e.npz")
    back = load_embeddings(tmp_path / "e.npz")
    assert (back.index == emb.index).all() and np.allclose(back.to_numpy(), emb.to_numpy())


def test_train_neighbours_only_from_earlier_seasons():
    products, sales, _, emb = _data()
    f = make_folds(products, sales, NEW_PRODUCT)[-1]
    feats = ImageNeighborFeatures(emb, k=5).fit(f.train_products, f.train_sales, NEW_PRODUCT)
    tr = feats.transform(f.train_products, train=True)
    first = f.train_products["season"] == f.train_products["season"].iloc[0]
    earliest = f.train_products.assign(o=f.train_products["year"] * 2
                                       + (f.train_products["season_type"] == "AW"))
    is_first = (earliest["o"] == earliest["o"].min()).to_numpy()
    # the earliest training season has no earlier neighbours -> NaN
    assert tr.loc[is_first, "img_nn_log_total"].isna().all()
    assert tr.loc[~is_first, "img_nn_log_total"].notna().all()
    te = feats.transform(f.test_products, train=False)
    assert te["img_nn_log_total"].notna().all()
    assert (te["img_nn_top_sim"] <= 1 + 1e-6).all()
    assert {"img_siblings", "img_pc0"} <= set(te.columns)


def test_missing_embeddings_are_handled():
    products, sales, _, emb = _data()
    emb = emb.iloc[::2]                                   # half the products have no image
    for task in (NEW_PRODUCT, SO_FORE):
        res = run(products, sales, task, [
            lambda: KNNImage(emb, k=5),
            lambda: LGBMImageForecaster(emb, k=5, n_estimators=30),
        ])
        assert np.isfinite(res["WAPE"]).all()


def test_image_models_beat_nothing_obviously_wrong():
    products, sales, demand, emb = _data()
    res = run(products, sales, NEW_PRODUCT, [CategoryCurve, lambda: KNNImage(emb, k=10)])
    w = res.groupby("model")["WAPE"].mean()
    # embeddings encode category, so image kNN should be in the same ballpark as category_curve
    assert w["knn_image"] < w["category_curve"] * 1.3
