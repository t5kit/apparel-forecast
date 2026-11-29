"""VISUELLE 2.0 adapter -> canonical schema (see ``schema.py``).

VISUELLE 2.0 (Skenderi et al., CVPR-W 2022; Nuna Lie fast-fashion data) is
distributed by the authors via a request form. Keep it in ``data/visuelle2``
(gitignored); never copy its rows into tests, docs or issues.

Files used (layout checked against the release, 2022-04 zip):

``sales.csv``  one row per item x shop (5355 items, 110 shops)
    external_code, retail, season ("SS17".."AW19"), category, color,
    image_path, fabric, release_date (always a Monday), restock (initial stock,
    units), "0".."11" (weekly units sold, week 1..12 since release).
    ``stfore_train.csv`` + ``stfore_test.csv`` hold the same rows with sales
    and stock divided by ``stfore_sales_norm_scalar.npy``; they are used only
    if ``sales.csv`` is absent (and are de-normalised automatically).
``restocks.csv`` (optional)  external_code, retail, year, week (ISO), qty.
    Deliveries in weeks 1..12 since release are added to stock at the start of
    that week. Deliveries before release are ignored: they do not match the
    initial stock and look unrelated to this selling window.
``price_discount_series.csv`` (optional)  external_code, retail,
    "0".."11" (weekly discount, 0..1), price (max-normalised launch price).

Without the optional files: ``launch_price`` = 1.0 placeholder,
``price`` / ``discount`` = NaN, and stock ignores replenishment.

Weekly sales are net of returns and are occasionally negative (~0.3% of
item-shop weeks, only in weeks 5, 6, 10, 11). Stock uses the net values;
``sales`` is clipped at 0 by default (``clip_negative_sales``).

Every item-shop row has >= ~6 units sold in 12 weeks: the release only contains
shops where the product sold, and ~70% of shops start selling 1+ weeks after the
product's first release. The shop count per product is therefore an outcome
(corr 0.98 with total sales) and is exposed as ``n_shops_observed``, not as the
planned ``n_shops`` attribute.

Even with restocks, ~0.7% of item-shops sell more than initial stock +
deliveries; stock is clipped at 0 there and the week counts as a stockout.

The authors' train/test split is ignored on purpose: our backtest splits by
season only (see ``tasks.py``).

``python -m apparel_forecast.data.visuelle2 data/visuelle2`` prints file
headers (column names and dtypes, never rows).
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import PRODUCT_COLUMNS, SALES_COLUMNS, validate

log = logging.getLogger(__name__)

RAW_SALES_FILES = ("sales.csv",)
STFORE_FILES = ("stfore_train.csv", "stfore_test.csv")
RESTOCKS_FILE = "restocks.csv"
PRICES_FILE = "price_discount_series.csv"
NORM_SCALAR_FILE = "stfore_sales_norm_scalar.npy"
PRODUCT_COL_CANDIDATES = ("external_code", "product_id", "item_id", "code", "item")
STOCK_COL_CANDIDATES = ("restock", "restocks", "stock", "initial_stock", "qty")
SHOP_COL = "retail"
ATTR_COLS = ("category", "color", "fabric")
N_WEEKS = 12
PLACEHOLDER_LAUNCH_PRICE = 1.0

_SEASON_RE = re.compile(r"^\s*(SS|AW|FW|PE|AI|PS|AS)\D*(\d{2}|\d{4})\s*$", re.IGNORECASE)
_SEASON_TYPE = {"SS": "SS", "PE": "SS", "PS": "SS", "AW": "AW", "FW": "AW", "AI": "AW", "AS": "AW"}


# --------------------------------------------------------------------------- io


def inspect(root: str | Path) -> dict[str, pd.Series]:
    """Return {file name: dtypes} for every CSV under ``root``. Shows no row values."""
    out = {}
    for path in sorted(Path(root).rglob("*.csv")):
        out[str(path.relative_to(root))] = pd.read_csv(path, nrows=200).dtypes
    return out


def default_files(root: str | Path) -> tuple[str, ...]:
    """``sales.csv`` (raw units) if present, else the normalised stfore pair."""
    return RAW_SALES_FILES if (Path(root) / RAW_SALES_FILES[0]).exists() else STFORE_FILES


def read_raw(root: str | Path, files: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Concatenate item-shop sales files. Drops pandas index columns ('Unnamed: 0')."""
    root = Path(root)
    files = files or default_files(root)
    frames = []
    for name in files:
        path = root / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (expected VISUELLE 2.0 file {name!r})")
        df = pd.read_csv(path)
        frames.append(df.loc[:, ~df.columns.str.startswith("Unnamed:")])
    cols = [list(f.columns) for f in frames]
    if any(c != cols[0] for c in cols):
        raise ValueError(f"files {files} have different columns: {cols}")
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------- column detection


def detect_week_columns(raw: pd.DataFrame, n_weeks: int = N_WEEKS) -> list[str]:
    """Weekly columns: named 0..n-1 / 1..n if present, else the last ``n_weeks`` columns."""
    cols = list(raw.columns)
    names = [str(c) for c in cols]
    for start in (0, 1):
        wanted = [str(i) for i in range(start, start + n_weeks)]
        if all(w in names for w in wanted):
            return [cols[names.index(w)] for w in wanted]
    week_cols = cols[-n_weeks:]
    non_numeric = [c for c in week_cols if not pd.api.types.is_numeric_dtype(raw[c])]
    if non_numeric:
        raise ValueError(f"expected the last {n_weeks} columns to be weekly values, "
                         f"but these are not numeric: {non_numeric}")
    return week_cols


def detect_stock_column(raw: pd.DataFrame, week_cols: list[str]) -> str:
    """Initial stock column: a known name if present, else the column right before the weeks."""
    for c in STOCK_COL_CANDIDATES:
        if c in raw.columns:
            return c
    cols = list(raw.columns)
    i = cols.index(week_cols[0])
    if i == 0 or not pd.api.types.is_numeric_dtype(raw[cols[i - 1]]):
        raise ValueError("could not find the stock / restock column; pass stock_col=...")
    return cols[i - 1]


def detect_product_column(raw: pd.DataFrame) -> str:
    for c in PRODUCT_COL_CANDIDATES:
        if c in raw.columns:
            return c
    raise ValueError(f"no product id column among {PRODUCT_COL_CANDIDATES}; "
                     f"columns are {list(raw.columns)}; pass product_col=...")


# ------------------------------------------------------------------- seasons


def normalize_season(value) -> str | None:
    """'SS17', 'SS2017', 'PE17', 'AI18', 'FW-19' -> 'SS17' / 'AW18' / ... None if unparseable."""
    m = _SEASON_RE.match(str(value))
    if not m:
        return None
    return f"{_SEASON_TYPE[m.group(1).upper()]}{m.group(2)[-2:]}"


def season_from_date(d: pd.Timestamp) -> str:
    """Feb-Jul -> SS of that year; Aug-Dec -> AW of that year; Jan -> AW of previous year."""
    if 2 <= d.month <= 7:
        return f"SS{d.year % 100:02d}"
    year = d.year if d.month >= 8 else d.year - 1
    return f"AW{year % 100:02d}"


def _seasons(raw: pd.DataFrame, product_col: str, season_col: str | None) -> pd.Series:
    """One season per product (never split across shops, which would leak across folds)."""
    if season_col and season_col in raw.columns:
        parsed = raw[season_col].map(normalize_season)
        if parsed.notna().all():
            if parsed.groupby(raw[product_col]).nunique().max() > 1:
                raise ValueError(f"{season_col!r} differs across shops for some products")
            return parsed
        bad = raw.loc[parsed.isna(), season_col].astype(str).unique()[:5].tolist()
        log.warning("unparseable season values %s; deriving season from release_date", bad)
    first_release = raw.groupby(product_col)["release_date"].transform("min")
    return first_release.map(season_from_date)


# -------------------------------------------------------- optional side tables


def _week_since_release(year, iso_week, release_date) -> pd.Series:
    """1-based week since release for an ISO (year, week) date; release weeks start Monday."""
    start = pd.to_datetime(year.astype(str) + "-" + iso_week.astype(str) + "-1", format="%G-%V-%u")
    release_monday = release_date - pd.to_timedelta(release_date.dt.dayofweek, unit="D")
    return (start - release_monday).dt.days // 7 + 1


def restock_matrix(restocks: pd.DataFrame, keys: pd.DataFrame, product_col: str,
                   n_weeks: int = N_WEEKS) -> np.ndarray:
    """Units delivered per (row of ``keys``) x week 1..n_weeks since release."""
    m = restocks.merge(keys[[product_col, SHOP_COL, "release_date"]].reset_index(),
                       on=[product_col, SHOP_COL])
    m["wk"] = _week_since_release(m["year"], m["week"], m["release_date"])
    m = m[m["wk"].between(1, n_weeks)]
    out = np.zeros((len(keys), n_weeks))
    np.add.at(out, (m["index"].to_numpy(), m["wk"].to_numpy() - 1), m["qty"].to_numpy(float))
    return out


def _price_tables(prices: pd.DataFrame, keys: pd.DataFrame, product_col: str, n_weeks: int):
    """(launch_price per row, weekly discount matrix) aligned with ``keys``."""
    week_cols = detect_week_columns(prices.drop(columns=["price"]), n_weeks)
    m = keys[[product_col, SHOP_COL]].merge(prices, on=[product_col, SHOP_COL], how="left")
    n_missing = int(m["price"].isna().sum())
    if n_missing:
        # launch price: same product's other shops, else overall median; discount: none
        log.warning("%d item-shops have no price row; filled", n_missing)
        m["price"] = m["price"].fillna(m.groupby(product_col)["price"].transform("median"))
        m["price"] = m["price"].fillna(m["price"].median())
    n_nan = int(m[week_cols].isna().to_numpy().sum())
    if n_nan:
        log.warning("%d missing weekly discounts; treated as no discount", n_nan)
        m[week_cols] = m[week_cols].fillna(0.0)
    return m["price"].to_numpy(float), m[week_cols].to_numpy(float)


# --------------------------------------------------------------- conversion


def stock_and_stockout(sales_mat: np.ndarray, initial: np.ndarray,
                       deliveries: np.ndarray | None = None):
    """Start-of-week stock and sold-out flag per item-shop x week.

    Deliveries in week w are available from the start of week w. A week is a
    stockout when nothing is left at its end (sales were capped by stock).
    """
    if deliveries is None:
        deliveries = np.zeros_like(sales_mat)
    sold_before = np.cumsum(sales_mat, axis=1) - sales_mat
    stock = initial[:, None] + np.cumsum(deliveries, axis=1) - sold_before
    stock = np.clip(stock, 0, None)
    stockout = stock - sales_mat <= 0
    return stock, stockout


def _denormalize(raw, week_cols, stock_col, root, mode):
    """Multiply normalised sales (and stock in the same units) back to units."""
    if mode is False:
        return raw
    path = Path(root) / NORM_SCALAR_FILE
    looks_normalized = raw[week_cols].to_numpy().max() <= 1.0
    if mode == "auto" and not (looks_normalized and path.exists()):
        return raw
    if not path.exists():
        raise FileNotFoundError(f"denormalize=True but {path} is missing")
    scalar = float(np.load(path).ravel()[0])
    raw = raw.copy()
    raw[week_cols] = raw[week_cols] * scalar
    raw[stock_col] = raw[stock_col] * scalar
    log.info("sales and stock multiplied by normalisation scalar %.3f", scalar)
    return raw


def to_item_shop(
    raw: pd.DataFrame,
    product_col: str | None = None,
    stock_col: str | None = None,
    season_col: str | None = "season",
    restocks: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
    n_weeks: int = N_WEEKS,
    clip_negative_sales: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Item-shop level tables (``product_id`` = '<product>_<shop>') in canonical schema."""
    product_col = product_col or detect_product_column(raw)
    week_cols = detect_week_columns(raw, n_weeks)
    stock_col = stock_col or detect_stock_column(raw, week_cols)
    missing = [c for c in (SHOP_COL, "release_date", *ATTR_COLS) if c not in raw.columns]
    if missing:
        raise ValueError(f"missing VISUELLE 2.0 columns {missing}")
    raw = raw.assign(release_date=pd.to_datetime(raw["release_date"])).reset_index(drop=True)
    if raw.duplicated([product_col, SHOP_COL]).any():
        raise ValueError(f"duplicate ({product_col}, {SHOP_COL}) rows")

    if prices is not None:
        launch_price, discount = _price_tables(prices, raw, product_col, n_weeks)
    else:
        launch_price = np.full(len(raw), PLACEHOLDER_LAUNCH_PRICE)
        discount = np.full((len(raw), n_weeks), np.nan)

    ids = raw[product_col].astype(str) + "_" + raw[SHOP_COL].astype(str)
    season = _seasons(raw, product_col, season_col)
    products = pd.DataFrame({
        "product_id": ids,
        "base_product_id": raw[product_col].astype(str),
        "shop": raw[SHOP_COL].astype(str),
        **{c: raw[c].astype(str) for c in ATTR_COLS},
        "season": season,
        "season_type": season.str[:2],
        "year": 2000 + season.str[2:].astype(int),
        "release_date": raw["release_date"],
        "launch_price": launch_price,
        # shops that carried AND sold the product (rows exist only for shops with sales,
        # many added after launch): NOT a planned attribute, never a test-time input
        "n_shops_observed": raw.groupby(product_col)[SHOP_COL].transform("nunique").to_numpy(),
    })

    sales_mat = raw[week_cols].to_numpy(dtype=float)
    initial = raw[stock_col].to_numpy(dtype=float)
    if set(np.unique(initial[~np.isnan(initial)])) <= {0.0, 1.0}:
        log.warning("column %r looks like a 0/1 restock flag, not a quantity: "
                    "stock is unknown (NaN) and stockout is False", stock_col)
        stock = np.full_like(sales_mat, np.nan)
        stockout = np.zeros_like(sales_mat, dtype=bool)
    else:
        deliveries = None
        if restocks is not None:
            deliveries = restock_matrix(restocks, raw, product_col, n_weeks)
        stock, stockout = stock_and_stockout(sales_mat, initial, deliveries)

    n_neg = int((sales_mat < 0).sum())
    if n_neg and clip_negative_sales:
        log.info("%d negative weekly sales (returns) clipped to 0", n_neg)
        sales_mat = np.clip(sales_mat, 0, None)

    n = len(raw)
    sales = pd.DataFrame({
        "product_id": np.repeat(ids.to_numpy(), n_weeks),
        "week": np.tile(np.arange(1, n_weeks + 1), n),
        "sales": sales_mat.ravel(),
        "stock": stock.ravel(),
        "price": (launch_price[:, None] * (1 - discount)).ravel(),
        "discount": discount.ravel(),
        "stockout": stockout.ravel(),
    })
    return products, sales


def aggregate_to_product(products: pd.DataFrame, sales: pd.DataFrame):
    """Sum item-shop rows into one row per product (week = week since release at each shop).

    ``stockout`` is True if any shop sold out that week (the total is then censored);
    ``stockout_share`` is the fraction of shops that did. ``launch_price`` is the
    median over shops (it differs across shops for some products); ``price`` and
    ``discount`` are shop means.
    """
    attrs = products.groupby("base_product_id")[list(ATTR_COLS)].nunique()
    if (attrs > 1).any().any():
        raise ValueError("category/color/fabric differ across shops for some products")

    first = products.sort_values("release_date").groupby("base_product_id", sort=False)
    prod = first.agg(
        category=("category", "first"), color=("color", "first"), fabric=("fabric", "first"),
        season=("season", "first"), season_type=("season_type", "first"), year=("year", "first"),
        release_date=("release_date", "first"), launch_price=("launch_price", "median"),
        n_shops_observed=("n_shops_observed", "first"),
    ).reset_index().rename(columns={"base_product_id": "product_id"})

    s = sales.merge(products[["product_id", "base_product_id"]], on="product_id")
    agg = s.groupby(["base_product_id", "week"], sort=True).agg(
        sales=("sales", "sum"),
        stock=("stock", lambda x: x.sum(min_count=len(x))),
        price=("price", "mean"),
        discount=("discount", "mean"),
        stockout=("stockout", "any"),
        stockout_share=("stockout", "mean"),
    ).reset_index().rename(columns={"base_product_id": "product_id"})
    return prod, agg


def load(
    root: str | Path = "data/visuelle2",
    level: str = "product",
    denormalize: bool | str = "auto",
    product_col: str | None = None,
    stock_col: str | None = None,
    season_col: str | None = "season",
    files: tuple[str, ...] | None = None,
    use_restocks: bool = True,
    use_prices: bool = True,
    clip_negative_sales: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load VISUELLE 2.0 as canonical (products, sales).

    level: "product" (sum over shops; default, comparable to the synthetic benchmark)
           or "item_shop" (one series per product x shop, as in the original paper).
    ``restocks.csv`` / ``price_discount_series.csv`` are used when present.
    """
    if level not in ("product", "item_shop"):
        raise ValueError(f"level must be 'product' or 'item_shop', got {level!r}")
    root = Path(root)
    raw = read_raw(root, files)
    week_cols = detect_week_columns(raw)
    stock_col = stock_col or detect_stock_column(raw, week_cols)
    raw = _denormalize(raw, week_cols, stock_col, root, denormalize)

    restocks = pd.read_csv(root / RESTOCKS_FILE) if use_restocks and (root / RESTOCKS_FILE).exists() else None
    prices = pd.read_csv(root / PRICES_FILE) if use_prices and (root / PRICES_FILE).exists() else None
    products, sales = to_item_shop(raw, product_col, stock_col, season_col, restocks, prices,
                                   clip_negative_sales=clip_negative_sales)
    if level == "product":
        products, sales = aggregate_to_product(products, sales)
    products = products[PRODUCT_COLUMNS + [c for c in products.columns if c not in PRODUCT_COLUMNS]]
    sales = sales[SALES_COLUMNS + [c for c in sales.columns if c not in SALES_COLUMNS]]
    validate(products, sales)
    return products, sales


def _main(argv: list[str]) -> None:
    root = argv[1] if len(argv) > 1 else "data/visuelle2"
    for name, dtypes in inspect(root).items():
        print(f"\n== {name} ({len(dtypes)} columns)")
        print(dtypes.to_string())


if __name__ == "__main__":
    _main(sys.argv)
