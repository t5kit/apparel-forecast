"""Models that use product-image embeddings (see ``features/image.py``).

knn_image   mean lifecycle curve of the k visually most similar training products
            (the "ImageKNN" baseline of the VISUELLE papers).
lgbm_image  LGBMForecaster + image-neighbour features.

Embeddings are passed in as a DataFrame indexed by image id (``base_product_id``
for item-shop data, else ``product_id``). Products without an embedding fall
back to the global curve (knn_image) or NaN features (lgbm_image).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.image import ImageNeighborFeatures, image_key
from .baselines import _CurveModel
from .base import wide
from .gbm import LGBMForecaster


class KNNImage(_CurveModel):
    name = "knn_image"

    def __init__(self, embeddings: pd.DataFrame, k: int = 10):
        self.emb, self.k = embeddings, k

    def fit(self, products, sales, task):
        self.weeks = list(range(1, task.horizon + 1))
        curves = wide(sales, self.weeks).reindex(products["product_id"]).fillna(0.0)
        curves.index = image_key(products).to_numpy()
        per_key = curves.groupby(level=0).mean()
        per_key = per_key[per_key.index.isin(self.emb.index)]
        self.keys_ = per_key.index.to_numpy()
        self.curves_ = per_key.to_numpy()
        self.E_ = self.emb.loc[self.keys_].to_numpy(np.float32)
        self.global_ = wide(sales, self.weeks).mean(axis=0).to_numpy()
        return self

    def _curves(self, products):
        keys = image_key(products).to_numpy()
        uniq = pd.unique(keys)
        has = np.isin(uniq, self.emb.index)
        table = np.tile(self.global_, (len(uniq), 1))
        if has.any():
            E = self.emb.loc[uniq[has]].to_numpy(np.float32)
            k = min(self.k, len(self.keys_))
            rows = []
            for i in range(0, len(E), 1024):
                S = E[i:i + 1024] @ self.E_.T
                idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
                rows.append(self.curves_[idx].mean(axis=1))
            table[has] = np.vstack(rows)
        c = pd.DataFrame(table, index=uniq, columns=self.weeks).loc[keys]
        c.index = pd.Index(products["product_id"].to_numpy(), name="product_id")
        return c


class LGBMImageForecaster(LGBMForecaster):
    def __init__(self, embeddings: pd.DataFrame, k: int = 10, n_pca: int = 8,
                 sibling_sim: float = 0.9, **kwargs):
        super().__init__(**kwargs)
        self.img = ImageNeighborFeatures(embeddings, k=k, n_pca=n_pca, sibling_sim=sibling_sim)
        self.name = self.name.replace("lgbm", "lgbm_image", 1)

    def prepare(self, products, sales, task):
        super().prepare(products, sales, task)
        self.img.fit(products, sales, task)
        return self

    def features(self, products, observed, task, train: bool = False):
        X = super().features(products, observed, task, train)
        F = self.img.transform(products, train=train)
        return X.merge(F, left_on="product_id", right_index=True, how="left")
