"""Canonical data schema.

Every data source (synthetic, VISUELLE 2.0, your own POS export) is converted
into these two tables by an adapter. Models and backtests only see this schema,
so no dataset-specific code leaks into the core library.

products
    product_id   : str   unique product (style-colour) id
    category     : str   e.g. "dress", "coat"
    color        : str
    fabric       : str
    season       : str   e.g. "AW19" / "SS19"
    season_type  : str   "SS" or "AW"
    year         : int
    release_date : date  first selling day
    launch_price : float list price at launch
    n_shops      : int   (optional) planned number of stores carrying the product.
                         Treated as known before launch (allocation plan).

sales  (one row per product x week since release)
    product_id : str
    week       : int   1-based week since release
    sales      : float observed units sold (censored by stock)
    stock      : float units on hand at the start of the week
    price      : float selling price that week
    discount   : float 0..1, markdown rate vs launch_price
    stockout   : bool  True if stock ran out during the week (sales <= demand)
"""
from __future__ import annotations

import pandas as pd

PRODUCT_COLUMNS = [
    "product_id", "category", "color", "fabric", "season",
    "season_type", "year", "release_date", "launch_price",
]
SALES_COLUMNS = ["product_id", "week", "sales", "stock", "price", "discount", "stockout"]
CATEGORICAL_ATTRS = ["category", "color", "fabric", "season_type"]
OPTIONAL_PLANNED_ATTRS = ["n_shops"]  # used by models only when present


COLUMN_HELP = {
    "product_id": "product (style-colour) id, same values in both files",
    "category": "e.g. dress, coat",
    "color": "colour name",
    "fabric": "material name",
    "season": "season label, e.g. SS19 / AW19",
    "season_type": "SS or AW",
    "year": "season year, e.g. 2019",
    "release_date": "first selling day, YYYY-MM-DD",
    "launch_price": "list price at launch",
    "week": "week since release, 1 = first week",
    "sales": "units sold that week",
    "stock": "units on hand at the start of the week",
    "price": "selling price that week",
    "discount": "markdown rate 0..1 (0.3 = 30% off)",
    "stockout": "true if the item sold out that week, else false",
}
MIN_SEASONS = 3  # backtests train on >= 2 earlier seasons and test on a later one
_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f", ""}


class SchemaError(ValueError):
    """Input data does not follow the canonical schema (message says how to fix it)."""


def _examples(values, n: int = 5) -> str:
    v = list(dict.fromkeys(values))
    more = f" ... ({len(v)} in total)" if len(v) > n else ""
    return ", ".join(map(str, v[:n])) + more


def _missing(df: pd.DataFrame, required: list[str], table: str) -> list[str]:
    miss = [c for c in required if c not in df.columns]
    if not miss:
        return []
    lines = [f"{table}: missing column(s):"] + [f"  - {c}: {COLUMN_HELP[c]}" for c in miss]
    lines.append(f"  columns found: {', '.join(map(str, df.columns))}")
    return lines


def _to_bool(col: pd.Series) -> pd.Series:
    if col.dtype == bool:
        return col
    txt = col.astype(str).str.strip().str.lower().replace({"nan": "", "none": ""})
    bad = ~txt.isin(_TRUE | _FALSE)
    if bad.any():
        raise SchemaError(f"sales.stockout: use true/false (or 1/0); found {_examples(col[bad])}")
    return txt.isin(_TRUE)


def load_csv(products_path, sales_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read your own data in the canonical schema, coerce types and validate it.

    product_id is read as text in both files (so "0012" and 12 do not silently
    mismatch), release_date as a date and stockout from true/false or 1/0."""
    products = pd.read_csv(products_path, dtype={"product_id": str})
    sales = pd.read_csv(sales_path, dtype={"product_id": str})
    problems = _missing(products, PRODUCT_COLUMNS, f"products ({products_path})")
    problems += _missing(sales, SALES_COLUMNS, f"sales ({sales_path})")
    if problems:
        raise SchemaError("\n".join(problems))
    dates = pd.to_datetime(products["release_date"], errors="coerce")
    if dates.isna().any():
        raise SchemaError("products.release_date: use YYYY-MM-DD; could not read "
                          + _examples(products.loc[dates.isna(), "release_date"]))
    products["release_date"] = dates
    sales["stockout"] = _to_bool(sales["stockout"])
    validate(products, sales)
    if (sales["sales"] < 0).any():  # adapters may keep returns on purpose; own CSVs should not
        raise SchemaError("sales.sales: negative values (returns?); clip them to 0")
    return products, sales


OPTIONAL_VALUES = {"stock", "price", "discount"}  # may be left empty when unknown


def _numeric(df: pd.DataFrame, cols: list[str], table: str) -> list[str]:
    out = []
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = v.isna() & df[c].notna()
        if bad.any():
            out.append(f"{table}.{c}: must be numeric; found {_examples(df.loc[bad, c])}")
        elif v.isna().any() and c not in OPTIONAL_VALUES:
            out.append(f"{table}.{c}: {int(v.isna().sum())} empty value(s); fill them in")
    return out


def validate(products: pd.DataFrame, sales: pd.DataFrame) -> None:
    """Raise ``SchemaError`` listing every problem found, with a hint how to fix it."""
    problems = _missing(products, PRODUCT_COLUMNS, "products")
    problems += _missing(sales, SALES_COLUMNS, "sales")
    if problems:
        raise SchemaError("\n".join(problems))
    if products.empty or sales.empty:
        raise SchemaError("products and sales must both have rows")

    problems += _numeric(products, ["year", "launch_price"], "products")
    problems += _numeric(sales, ["week", "sales", "stock", "price", "discount"], "sales")
    if problems:
        raise SchemaError("\n".join(problems))

    dup = products["product_id"][products["product_id"].duplicated()]
    if len(dup):
        problems.append(f"products.product_id: must be unique; duplicated {_examples(dup)}")
    st = products["season_type"].astype(str)
    if not st.isin(["SS", "AW"]).all():
        problems.append(f"products.season_type: use SS or AW; found {_examples(st[~st.isin(['SS', 'AW'])])}")
    per_season = products.groupby("season")[["year", "season_type"]].nunique()
    mixed = per_season[(per_season > 1).any(axis=1)].index
    if len(mixed):
        problems.append(f"products.season: each season needs one year and one season_type; "
                        f"mixed in {_examples(mixed)}")
    n_seasons = products["season"].nunique()
    if n_seasons < MIN_SEASONS:
        problems.append(f"products.season: backtests need >= {MIN_SEASONS} seasons "
                        f"(2 to train, 1 to test); found {n_seasons}")

    orphan = set(sales["product_id"]) - set(products["product_id"])
    if orphan:
        problems.append(f"sales.product_id: {len(orphan)} id(s) not in products, e.g. {_examples(sorted(orphan, key=str))}"
                        " (check that ids are written the same way in both files)")
    week = pd.to_numeric(sales["week"])
    if ((week < 1) | (week != week.round())).any():
        problems.append(f"sales.week: whole numbers from 1 (first week); found {_examples(week[(week < 1) | (week != week.round())])}")
    dupw = sales[sales.duplicated(["product_id", "week"])]
    if len(dupw):
        problems.append("sales: one row per product and week; duplicated "
                        + _examples(dupw["product_id"].astype(str) + " week " + dupw["week"].astype(str)))
    disc = pd.to_numeric(sales["discount"]).dropna()
    if ((disc < 0) | (disc > 1)).any():
        problems.append(f"sales.discount: must be 0..1 (0.3 = 30% off); found {_examples(disc[(disc < 0) | (disc > 1)])}")
    if problems:
        raise SchemaError("\n".join(problems))
