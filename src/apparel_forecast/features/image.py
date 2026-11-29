"""Image features: embeddings and image-neighbour features.

Embeddings come from a frozen, permissively licensed backbone (default
DINOv2-small, Apache-2.0 code and weights). Nothing is trained or saved except
the embedding table, which is derived from the dataset and therefore stays in
``data/`` (gitignored) like the data itself.

``embed_images`` needs the optional extra:  pip install -e ".[image]"
The neighbour features below only need numpy / scikit-learn.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DEFAULT_MODEL = "facebook/dinov2-small"


# ----------------------------------------------------------------- embeddings


def embed_images(items: Iterable[tuple[str, "PIL.Image.Image"]], model_name: str = DEFAULT_MODEL,
                 batch_size: int = 32, device: str | None = None) -> pd.DataFrame:
    """(id, PIL image) pairs -> DataFrame indexed by id, L2-normalised CLS embeddings."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    ids, vecs, batch_ids, batch_imgs = [], [], [], []

    def flush():
        with torch.no_grad():
            inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
            out = model(**inputs).pooler_output
            out = torch.nn.functional.normalize(out, dim=1)
        vecs.append(out.cpu().numpy().astype(np.float32))
        ids.extend(batch_ids)
        batch_ids.clear()
        batch_imgs.clear()

    for pid, img in items:
        batch_ids.append(str(pid))
        batch_imgs.append(img.convert("RGB"))
        if len(batch_imgs) == batch_size:
            flush()
    if batch_imgs:
        flush()
    emb = np.vstack(vecs)
    return pd.DataFrame(emb, index=pd.Index(ids, name="image_id"),
                        columns=[f"emb_{i}" for i in range(emb.shape[1])])


def save_embeddings(emb: pd.DataFrame, path) -> None:
    np.savez_compressed(path, ids=emb.index.to_numpy(str), emb=emb.to_numpy(np.float32))


def load_embeddings(path) -> pd.DataFrame:
    z = np.load(path, allow_pickle=False)
    emb = z["emb"]
    return pd.DataFrame(emb, index=pd.Index(z["ids"].astype(str), name="image_id"),
                        columns=[f"emb_{i}" for i in range(emb.shape[1])])


# ------------------------------------------------------- neighbour features


def _season_ord(products: pd.DataFrame) -> np.ndarray:
    return (products["year"].to_numpy() * 2 + (products["season_type"] == "AW").to_numpy()).astype(int)


def image_key(products: pd.DataFrame) -> pd.Series:
    """Embedding key: base product (item-shop rows share their product's image)."""
    col = "base_product_id" if "base_product_id" in products.columns else "product_id"
    return products[col].astype(str)


class ImageNeighborFeatures:
    """Features from visually similar *past* products.

    For each product: similarity-weighted mean log total sales (per shop when
    ``n_shops`` is known at product level) of its k most similar training products, the top / mean similarity, the number of
    near-duplicates in its own season ("siblings": same design in other colours
    or close variants), and a few PCA components of the embedding.

    Leakage rule: for a training product, neighbours come only from strictly
    earlier seasons, mirroring test time where all training seasons are earlier.
    """

    def __init__(self, embeddings: pd.DataFrame, k: int = 10, n_pca: int = 8,
                 sibling_sim: float = 0.9, chunk: int = 1024):
        self.emb = embeddings
        self.k, self.n_pca, self.sibling_sim, self.chunk = k, n_pca, sibling_sim, chunk

    def _base_table(self, products: pd.DataFrame, sales: pd.DataFrame | None, horizon: int):
        """One row per base product: season ordinal, embedding, mean log total per series."""
        df = pd.DataFrame({"key": image_key(products).to_numpy(), "ord": _season_ord(products),
                           "product_id": products["product_id"].to_numpy()})
        if sales is not None:
            from ..models.base import wide  # local import: models imports this module

            tot = df["product_id"].map(wide(sales, range(1, horizon + 1)).sum(axis=1)).fillna(0.0)
            shops = next((c for c in ("n_shops", "n_shops_observed") if c in products.columns), None)
            if shops and "base_product_id" not in products.columns:
                # product level: neighbour (training, i.e. past) sales per shop, so growth in
                # distribution breadth over seasons doesn't bias the neighbour level. Only
                # training products' counts are used here, never the query product's.
                tot = tot / products[shops].clip(lower=1).to_numpy()
            df["log_total"] = np.log1p(tot.to_numpy())
            base = df.groupby("key").agg(ord=("ord", "min"), log_total=("log_total", "mean"))
        else:
            base = df.groupby("key").agg(ord=("ord", "min"))
        return base[base.index.isin(self.emb.index)]

    def fit(self, products: pd.DataFrame, sales: pd.DataFrame, task) -> "ImageNeighborFeatures":
        self.horizon_ = task.horizon
        base = self._base_table(products, sales, task.horizon)
        self.train_keys_ = base.index.to_numpy()
        self.train_ord_ = base["ord"].to_numpy()
        self.train_y_ = base["log_total"].to_numpy()
        self.train_E_ = self.emb.loc[self.train_keys_].to_numpy(np.float32)
        self.pca_ = PCA(min(self.n_pca, len(base)), random_state=0).fit(self.train_E_)
        return self

    def transform(self, products: pd.DataFrame, train: bool) -> pd.DataFrame:
        """Feature table indexed by product_id (rows without an image get NaN)."""
        base = self._base_table(products, None, self.horizon_)
        keys, ords = base.index.to_numpy(), base["ord"].to_numpy()
        E = self.emb.loc[keys].to_numpy(np.float32)
        n = len(keys)
        out = {name: np.full(n, np.nan) for name in
               ("img_nn_log_total", "img_nn_top_sim", "img_nn_mean_sim", "img_siblings")}
        k = min(self.k, len(self.train_keys_))
        for i in range(0, n, self.chunk):
            sl = slice(i, i + self.chunk)
            S = E[sl] @ self.train_E_.T
            if train:  # neighbours only from strictly earlier seasons
                S = np.where(self.train_ord_[None, :] < ords[sl, None], S, -np.inf)
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            s = np.take_along_axis(S, idx, axis=1)
            valid = np.isfinite(s)
            w = np.where(valid, np.clip(s, 1e-6, None), 0.0)
            has = valid.any(axis=1)
            y = self.train_y_[idx]
            out["img_nn_log_total"][sl] = np.where(
                has, (w * np.where(valid, y, 0)).sum(1) / np.maximum(w.sum(1), 1e-12), np.nan)
            out["img_nn_top_sim"][sl] = np.where(has, np.where(valid, s, -np.inf).max(1), np.nan)
            out["img_nn_mean_sim"][sl] = np.where(
                has, np.where(valid, s, 0).sum(1) / np.maximum(valid.sum(1), 1), np.nan)
            # siblings: near-duplicates among the given products of the same season
            Ss = E[sl] @ E.T
            same = ords[sl, None] == ords[None, :]
            sib = (Ss >= self.sibling_sim) & same
            sib[np.arange(sib.shape[0]), np.arange(i, i + sib.shape[0])] = False
            out["img_siblings"][sl] = sib.sum(1)
        feats = pd.DataFrame(out, index=keys)
        pcs = self.pca_.transform(E)
        for j in range(pcs.shape[1]):
            feats[f"img_pc{j}"] = pcs[:, j]
        key = image_key(products)
        res = feats.reindex(key.to_numpy())
        res.index = products["product_id"].to_numpy()
        return res
