"""Step 2: data quality check of sales_weekly + build summary tables used by later checks.

Output (analysis/data):
  dq_sales_checks.csv          one row per check with result
  sales_week_summary.csv       chain totals by week (units, revenue, # stores, # products)
  store_week_panel.csv         store x week totals (only weeks with any sale)
  product_sales_summary.csv    per-product first/last week, # weeks, # stores, units, revenue
  price_outliers.csv           rows whose price is >5x or <1/5 of the product's median price
"""
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw data"
OUT = ROOT / "analysis" / "data"                # core analysis tables
MID = OUT / "intermediate"                      # intermediate build files
SUP = OUT / "dq_support"                        # DQ evidence and lookup tables
FULL = OUT / "full_clean"                       # cleaned full-data tables (all stores/weeks)
for d in (MID, SUP, FULL):
    d.mkdir(parents=True, exist_ok=True)


def load_sales() -> pd.DataFrame:
    t = pq.read_table(RAW / "sales_weekly" / "sales_weekly")
    # ids are all-digit strings; int32 keeps 30M rows within memory
    for c in ["store_id", "product_id"]:
        assert pc.all(pc.match_substring_regex(t[c], r"^\d+$")).as_py(), f"non-numeric {c}"
        t = t.set_column(t.schema.get_field_index(c), c, pc.cast(t[c], pa.int32()))
    df = t.to_pandas()
    df["week_start"] = pd.to_datetime(df["week_start"])
    return df


if __name__ == "__main__":
    s = load_sales()
    products = pd.read_csv(MID / "products_raw.csv", dtype={"product_id": "int32"})
    stores = pd.read_csv(MID / "stores_raw.csv", dtype={"store_id": "int32"})
    key = ["week_start", "store_id", "product_id"]

    checks = []
    def add(check, result, note=""):
        checks.append({"check": check, "result": result, "note": note})
        print(f"{check:<55} {result}  {note}")

    add("rows", f"{len(s):,}")
    add("null values (all columns)", int(s.isna().sum().sum()))
    add("duplicate week/store/product keys", int(s.duplicated(key).sum()))
    add("week range", f"{s.week_start.min().date()} to {s.week_start.max().date()}")
    add("# distinct weeks", s.week_start.nunique(), "expected 105 (Mon-start weeks)")
    add("weeks not starting Monday", int((s.week_start.dt.day_of_week != 0).sum()))
    weeks_all = pd.date_range(s.week_start.min(), s.week_start.max(), freq="W-MON")
    add("missing weeks in range", len(set(weeks_all) - set(s.week_start.unique())))
    add("units <= 0", int((s.units <= 0).sum()), "no returns/zero rows - data holds sales only")
    add("revenue <= 0", int((s.revenue_usd <= 0).sum()))
    add("|revenue/units - avg_price| > $0.01",
        int(((s.revenue_usd / s.units - s.avg_price_usd).abs() > 0.01).sum()))
    add("days_with_sales outside 1-7", int((~s.days_with_sales.between(1, 7)).sum()))
    add("days_with_sales > units", int((s.days_with_sales > s.units).sum()))
    add("store_id not in stores table", int((~s.store_id.isin(stores.store_id)).sum()))
    add("product_id not in products table", int((~s.product_id.isin(products.product_id)).sum()))
    add("stores with no sales", int((~stores.store_id.isin(s.store_id)).sum()))
    add("products with no sales", int((~products.product_id.isin(s.product_id)).sum()))
    add("share of rows with units=1", f"{(s.units == 1).mean():.1%}", "sparse long tail")

    # price outliers vs product's own median price
    med = s.groupby("product_id")["avg_price_usd"].transform("median")
    ratio = s.avg_price_usd / med
    out = s[(ratio > 5) | (ratio < 0.2)].assign(product_median_price=med, price_ratio=ratio)
    add("price >5x or <0.2x product median", f"{len(out):,}",
        f"{out.product_id.nunique():,} products; flag, don't drop (clearance/price errors)")
    out.to_csv(FULL / "price_outliers.csv", index=False)
    q = s.units.quantile([.5, .99, .9999])
    add("units p50/p99/p99.99/max", f"{q.iloc[0]:.0f}/{q.iloc[1]:.0f}/{q.iloc[2]:.0f}/{s.units.max()}")

    # chain-level weekly summary
    wk = s.groupby("week_start").agg(units=("units", "sum"), revenue_usd=("revenue_usd", "sum"),
                                     n_stores=("store_id", "nunique"),
                                     n_products=("product_id", "nunique")).reset_index()
    wk.to_csv(MID / "sales_week_summary.csv", index=False)

    # store x week panel
    sw = s.groupby(["store_id", "week_start"]).agg(
        units=("units", "sum"), revenue_usd=("revenue_usd", "sum"),
        n_products=("product_id", "nunique"), max_days_with_sales=("days_with_sales", "max")
    ).reset_index()
    sw.to_csv(MID / "store_week_panel.csv", index=False)

    # per-product summary from sales
    ps = s.groupby("product_id").agg(
        sales_first_week=("week_start", "min"), sales_last_week=("week_start", "max"),
        n_weeks=("week_start", "nunique"), n_stores_sales=("store_id", "nunique"),
        units_sales=("units", "sum"), revenue_sales=("revenue_usd", "sum"),
        median_price=("avg_price_usd", "median"), min_price=("avg_price_usd", "min"),
        max_price=("avg_price_usd", "max")).reset_index()
    ps.to_csv(MID / "product_sales_summary.csv", index=False)

    # reconcile products table against sales
    m = products.merge(ps, on="product_id", how="left")
    add("products: n_stores != distinct stores in sales", int((m.n_stores != m.n_stores_sales).sum()))
    add("products: total_units != sum units in sales", int((m.total_units != m.units_sales).sum()))
    fd = pd.to_datetime(m.first_date)
    ld = pd.to_datetime(m.last_date)
    add("products: first_date outside its first sales week",
        int(((fd < m.sales_first_week) | (fd > m.sales_first_week + pd.Timedelta(days=6))).sum()))
    add("products: last_date outside its last sales week",
        int(((ld < m.sales_last_week) | (ld > m.sales_last_week + pd.Timedelta(days=6))).sum()))

    pd.DataFrame(checks).to_csv(SUP / "dq_sales_checks.csv", index=False)
