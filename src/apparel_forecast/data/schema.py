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

PRODUCT_COLUMNS = [
    "product_id", "category", "color", "fabric", "season",
    "season_type", "year", "release_date", "launch_price",
]
SALES_COLUMNS = ["product_id", "week", "sales", "stock", "price", "discount", "stockout"]
CATEGORICAL_ATTRS = ["category", "color", "fabric", "season_type"]
OPTIONAL_PLANNED_ATTRS = ["n_shops"]  # used by models only when present


def validate(products, sales):
    missing_p = set(PRODUCT_COLUMNS) - set(products.columns)
    missing_s = set(SALES_COLUMNS) - set(sales.columns)
    if missing_p or missing_s:
        raise ValueError(f"missing columns: products={missing_p}, sales={missing_s}")
    if products["product_id"].duplicated().any():
        raise ValueError("duplicate product_id in products")
    orphan = set(sales["product_id"]) - set(products["product_id"])
    if orphan:
        raise ValueError(f"{len(orphan)} sales rows reference unknown products")
