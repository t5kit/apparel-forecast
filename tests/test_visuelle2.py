"""VISUELLE 2.0 adapter tests.

No real data here (dataset terms): files are written in the VISUELLE 2.0 layout
from the synthetic generator.
"""
import numpy as np
import pandas as pd
import pytest

from apparel_forecast.backtest import run
from apparel_forecast.data import visuelle2 as v2
from apparel_forecast.data.synthetic import generate
from apparel_forecast.models import CategoryCurve, KNNAttributes
from apparel_forecast.tasks import SO_FORE

N_SHOPS = 3


def _write_fake(root, stock_as_flag=False, normalize_by=None, with_season=False):
    """Split each synthetic product over shops and write stfore_{train,test}.csv."""
    products, sales, _ = generate(n_per_season=20, seed=3)
    wide = sales.pivot(index="product_id", columns="week", values="sales")
    stock0 = sales[sales["week"] == 1].set_index("product_id")["stock"]
    sold_out = sales.groupby("product_id")["stockout"].any()
    rng = np.random.default_rng(0)
    rows = []
    for p in products.itertuples():
        share = rng.dirichlet(np.ones(N_SHOPS))
        for shop in range(N_SHOPS):
            weekly = np.floor(wide.loc[p.product_id].to_numpy() * share[shop])
            if stock_as_flag:
                stock = 1.0
            elif sold_out[p.product_id]:
                stock = float(weekly.sum())        # shop sells its whole allocation
            else:
                stock = float(np.floor(stock0[p.product_id] * share[shop]))
            if normalize_by:
                weekly, stock = weekly / normalize_by, stock / normalize_by
            row = {"external_code": p.product_id, "retail": shop,
                   "season": p.season if with_season else None,
                   "category": p.category, "color": p.color, "fabric": p.fabric,
                   "release_date": pd.Timestamp(p.release_date) + pd.Timedelta(days=shop),
                   "image_path": f"{p.product_id}.png", "restock": stock}
            row.update({str(w): weekly[w] for w in range(12)})
            rows.append(row)
    df = pd.DataFrame(rows)
    if not with_season:
        df = df.drop(columns="season")
    cut = int(len(df) * 0.9)
    df.iloc[:cut].to_csv(root / "stfore_train.csv", index=False)
    df.iloc[cut:].to_csv(root / "stfore_test.csv", index=False)
    if normalize_by:
        np.save(root / v2.NORM_SCALAR_FILE, np.array(normalize_by))
    return products, df


def _write_raw_with_side_tables(root):
    """sales.csv (raw layout, with pandas index column) + restocks + prices."""
    _, df = _write_fake(root)
    df.insert(0, "Unnamed: 0", range(len(df)))
    df.to_csv(root / "sales.csv", index=False)
    first = df.iloc[0]
    rel = pd.Timestamp(first["release_date"])
    rel_monday = rel - pd.Timedelta(days=rel.dayofweek)
    in_week3 = rel_monday + pd.Timedelta(weeks=2)
    before = rel_monday - pd.Timedelta(weeks=3)
    iso3, isob = in_week3.isocalendar(), before.isocalendar()
    pd.DataFrame({
        "external_code": [first["external_code"]] * 2, "retail": [first["retail"]] * 2,
        "year": [iso3.year, isob.year], "week": [iso3.week, isob.week], "qty": [7, 100],
    }).to_csv(root / "restocks.csv", index=False)
    prices = df[["external_code", "retail"]].copy()
    for w in range(12):
        prices[str(w)] = 0.3 if w >= 6 else 0.0
    prices["price"] = 0.2
    prices = prices.iloc[:-1]                         # one item-shop without a price row
    prices.to_csv(root / "price_discount_series.csv", index=False)
    return df


def test_product_level_matches_shop_sum(tmp_path):
    products, df = _write_fake(tmp_path)
    p, s = v2.load(tmp_path)
    assert len(p) == len(products)
    assert (p["n_shops_observed"] == N_SHOPS).all()
    assert "n_shops" not in p.columns
    week_cols = [str(w) for w in range(12)]
    assert np.isclose(s["sales"].sum(), df[week_cols].to_numpy().sum())
    assert s.groupby("product_id")["week"].agg(["min", "max"]).eq([1, 12]).all().all()
    # seasons derived from dates match the generator's seasons
    m = p.merge(products[["product_id", "season"]], on="product_id", suffixes=("", "_true"))
    assert (m["season"] == m["season_true"]).all()


def test_item_shop_stock_and_stockout(tmp_path):
    _write_fake(tmp_path)
    p, s = v2.load(tmp_path, level="item_shop")
    assert len(p) == p["base_product_id"].nunique() * N_SHOPS
    assert (p["n_shops_observed"] == N_SHOPS).all()   # outcome, not a planned attribute
    assert "n_shops" not in p.columns
    assert (s["stock"] >= 0).all()
    assert (s.groupby("product_id")["stock"].diff().dropna() <= 0).all()  # no replenishment
    assert s["stockout"].any()
    # one season per product even though shops release on different days
    assert p.groupby("base_product_id")["season"].nunique().max() == 1


def test_restock_flag_means_unknown_stock(tmp_path):
    _write_fake(tmp_path, stock_as_flag=True)
    _, s = v2.load(tmp_path, level="item_shop")
    assert s["stock"].isna().all()
    assert not s["stockout"].any()


def test_denormalize_auto(tmp_path):
    _, df = _write_fake(tmp_path, normalize_by=500.0)
    _, s = v2.load(tmp_path)
    week_cols = [str(w) for w in range(12)]
    assert np.isclose(s["sales"].sum(), df[week_cols].to_numpy().sum() * 500.0)


def test_season_column_is_used_and_normalized(tmp_path):
    _write_fake(tmp_path, with_season=True)
    p, _ = v2.load(tmp_path)
    assert p["season"].str.match(r"^(SS|AW)\d{2}$").all()
    assert v2.normalize_season("PE2018") == "SS18"
    assert v2.normalize_season("FW-19") == "AW19"
    assert v2.season_from_date(pd.Timestamp("2019-01-15")) == "AW18"


def test_missing_files_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError):
        v2.load(tmp_path)
    _, df = _write_fake(tmp_path)
    df.drop(columns="external_code").to_csv(tmp_path / "stfore_train.csv", index=False)
    df.drop(columns="external_code").to_csv(tmp_path / "stfore_test.csv", index=False)
    with pytest.raises(ValueError, match="product id"):
        v2.load(tmp_path)


def test_inspect_returns_headers_only(tmp_path):
    _write_fake(tmp_path)
    info = v2.inspect(tmp_path)
    assert set(info) == {"stfore_train.csv", "stfore_test.csv"}
    assert "restock" in info["stfore_train.csv"].index


def test_backtest_runs_on_adapter_output(tmp_path):
    _write_fake(tmp_path)
    p, s = v2.load(tmp_path)
    res = run(p, s, SO_FORE, [CategoryCurve, KNNAttributes])
    assert len(res) > 0 and np.isfinite(res["WAPE"]).all()


def test_stock_with_deliveries():
    sales = np.array([[3.0, 3, 3, 3]])
    initial = np.array([5.0])
    deliveries = np.array([[0.0, 0, 4, 0]])
    stock, stockout = v2.stock_and_stockout(sales, initial, deliveries)
    assert stock.tolist() == [[5, 2, 3, 0]]          # 5; 5-3; 5-6+4 -> 3; 5+4-9 -> 0
    assert stockout.tolist() == [[False, True, True, True]]


def test_raw_sales_restocks_and_prices(tmp_path):
    df = _write_raw_with_side_tables(tmp_path)
    p, s = v2.load(tmp_path, level="item_shop")
    assert "Unnamed: 0" not in p.columns
    assert len(p) == len(df)                          # sales.csv used, not train+test twice
    first = f"{df.iloc[0]['external_code']}_{df.iloc[0]['retail']}"
    x = s[s["product_id"] == first].set_index("week")
    _, s0 = v2.load(tmp_path, level="item_shop", use_restocks=False)
    x0 = s0[s0["product_id"] == first].set_index("week")
    # the week-3 delivery adds stock from week 3 on; the pre-release one is ignored
    assert (x.loc[1:2, "stock"] == x0.loc[1:2, "stock"]).all()
    assert x.loc[3, "stock"] >= x0.loc[3, "stock"]
    assert x["stock"].sum() - x0["stock"].sum() <= 7 * 10
    assert np.allclose(p["launch_price"], 0.2)
    no_row = f"{df.iloc[-1]['external_code']}_{df.iloc[-1]['retail']}"
    late = s[(s["week"] >= 7) & (s["product_id"] != no_row)]
    assert np.allclose(late["discount"], 0.3)
    assert np.allclose(late["price"], 0.2 * 0.7)
    assert (s.loc[s["product_id"] == no_row, "discount"] == 0).all()
    assert s["price"].notna().all()
    pp, _ = v2.load(tmp_path)                         # product level aggregates prices too
    assert np.allclose(pp["launch_price"], 0.2)


def test_negative_sales_clipped_but_kept_in_stock(tmp_path):
    _, df = _write_fake(tmp_path)
    for f in ("stfore_train.csv", "stfore_test.csv"):
        d = pd.read_csv(tmp_path / f)
        d["4"] = -1.0                                  # a return in week 5 everywhere
        d.to_csv(tmp_path / f, index=False)
    _, s = v2.load(tmp_path, level="item_shop")
    assert (s["sales"] >= 0).all()
    _, raw = v2.load(tmp_path, level="item_shop", clip_negative_sales=False)
    assert (raw.loc[raw["week"] == 5, "sales"] == -1).all()
    assert (s["stock"] == raw["stock"]).all()          # stock follows net sales either way
