"""CSV loading and validation messages (synthetic data only)."""
import pandas as pd
import pytest

from apparel_forecast.data import SchemaError, load_csv, validate
from apparel_forecast.data.synthetic import generate


@pytest.fixture
def csvs(tmp_path):
    products, sales, _ = generate(n_per_season=10, seed=0)
    products = products.assign(product_id="00" + products["product_id"].astype(str))
    sales = sales.assign(product_id="00" + sales["product_id"].astype(str),
                         stockout=sales["stockout"].astype(int))
    return tmp_path, products, sales


def _write(tmp_path, products, sales):
    p, s = tmp_path / "products.csv", tmp_path / "sales.csv"
    products.to_csv(p, index=False)
    sales.to_csv(s, index=False)
    return p, s


def test_load_csv_roundtrip(csvs):
    tmp, products, sales = csvs
    p, s = load_csv(*_write(tmp, products, sales))
    assert p["product_id"].str.startswith("00").all()       # ids stay text
    assert s["stockout"].dtype == bool
    assert str(p["release_date"].dtype).startswith("datetime")


def test_missing_column_is_explained(csvs):
    tmp, products, sales = csvs
    with pytest.raises(SchemaError, match=r"release_date: first selling day"):
        load_csv(*_write(tmp, products.drop(columns="release_date"), sales))


def test_empty_price_and_stock_are_allowed(csvs):
    tmp, products, sales = csvs
    load_csv(*_write(tmp, products, sales.assign(price=None, stock=None)))


@pytest.mark.parametrize("change, message", [
    (lambda p, s: (p, s.assign(stockout="maybe")), "stockout: use true/false"),
    (lambda p, s: (p.assign(release_date="soon"), s), "release_date: use YYYY-MM-DD"),
    (lambda p, s: (p.assign(season_type="summer"), s), "season_type: use SS or AW"),
    (lambda p, s: (p, s.assign(discount=30)), "discount: must be 0..1"),
    (lambda p, s: (p, s.assign(sales=-1)), "negative values"),
    (lambda p, s: (p, s.assign(week=0)), "week: whole numbers from 1"),
    (lambda p, s: (p, s.assign(sales="x")), "sales.sales: must be numeric"),
    (lambda p, s: (p.iloc[1:], s), "not in products"),
    (lambda p, s: (p[p["season"].isin(p["season"].unique()[:2])],
                   s[s["product_id"].isin(p[p["season"].isin(p["season"].unique()[:2])]["product_id"])]),
     ">= 3 seasons"),
])
def test_bad_values_are_explained(csvs, change, message):
    tmp, products, sales = csvs
    with pytest.raises(SchemaError, match=message):
        load_csv(*_write(tmp, *change(products, sales)))


def test_validate_reports_duplicates():
    products, sales, _ = generate(n_per_season=10, seed=0)
    with pytest.raises(SchemaError, match="duplicated"):
        validate(products, pd.concat([sales, sales.iloc[:1]]))
