"""Step 5: slim analysis-ready copies of the core tables, restricted to comp Set B.
Needs: products_clean.csv (04), stores_clean.csv, store_week_comp_flags.csv (03), price_outliers.csv (02), raw sales parquet
Output (analysis/data):
  products_comp.csv            merchandise products sold in Set B; Set B metrics without the compB_ prefix
  stores_comp.csv              227 Set B stores, location + cohort fields only
  store_week_comp.csv          227 stores x 88 weeks, totals recomputed from sales_weekly_comp
  sales_weekly_comp.parquet    product x store x week sales in Set B for products_comp, with price_outlier flag
Set B = stores_clean.comp_B_core_88wk (comp_set "B" or "A+B"), weeks 2025-02-03 to 2026-10-05.
"""
from pathlib import Path
import glob
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw data"
OUT = ROOT / "analysis" / "data"                # core analysis tables
SUP = OUT / "dq_support"                        # DQ evidence and lookup tables
FULL = OUT / "full_clean"                       # cleaned full-data tables (all stores/weeks)
WEEK_FROM, WEEK_TO = pd.Timestamp("2025-02-03"), pd.Timestamp("2026-10-05")


def main():
    # ---- stores ----
    st = pd.read_csv(FULL / "stores_clean.csv", dtype={"zip": str})
    st = st[st.comp_B_core_88wk].copy()
    st["cohort"] = st.comp_A_full_105wk.map({True: "TX original (2024-10-07)", False: "feed expansion (2025-01-28)"})
    stores = st[["store_id", "city_clean", "city_metro", "city_state", "state", "zip", "lat", "lng",
                 "cohort", "comp_A_full_105wk"]].rename(columns={"city_clean": "city", "comp_A_full_105wk": "in_set_A"})
    b_ids = set(stores.store_id)

    # ---- products ----
    p = pd.read_csv(FULL / "products_clean.csv", encoding="utf-8-sig", parse_dates=["compB_first_week", "compB_last_week"])
    p = p[(p.product_scope == "merchandise") & p.compB_units.notna()].copy()
    keep = {"product_id": "product_id", "canonical_product_id": "canonical_product_id",
            "title_clean": "title", "brand_clean": "brand", "cat_L1": "cat_L1", "segment": "segment",
            "subsegment": "subsegment", "title_has_year": "title_year",
            "compB_first_week": "first_week", "compB_last_week": "last_week", "compB_weeks_sold": "weeks_sold",
            "compB_stores": "n_stores", "compB_units": "units",
            "compB_sell_through_weeks_pct": "sell_through_weeks_pct", "slow_mover": "slow_mover",
            "lifecycle_compB": "lifecycle"}
    products = p[list(keep)].rename(columns=keep)
    for c in ["weeks_sold", "n_stores", "units"]:
        products[c] = products[c].astype(int)
    p_ids = set(products.product_id)

    # ---- sales ----
    parts = []
    for f in sorted(glob.glob(str(RAW / "sales_weekly" / "**" / "*.parquet"), recursive=True)):
        d = pq.read_table(f).to_pandas()
        d["store_id"] = d.store_id.astype("int32")
        d["product_id"] = d.product_id.astype("int32")
        d["week_start"] = pd.to_datetime(d.week_start)
        d = d[d.store_id.isin(b_ids) & d.product_id.isin(p_ids) & d.week_start.between(WEEK_FROM, WEEK_TO)]
        parts.append(d)
    s = pd.concat(parts, ignore_index=True)
    po = pd.read_csv(FULL / "price_outliers.csv", usecols=["week_start", "store_id", "product_id"], parse_dates=["week_start"])
    po["price_outlier"] = True
    s = s.merge(po, on=["week_start", "store_id", "product_id"], how="left")
    s["price_outlier"] = s.price_outlier.astype("boolean").fillna(False).astype(bool)
    s = s.sort_values(["week_start", "store_id", "product_id"]).reset_index(drop=True)

    # product revenue + price from comp sales (price excludes outlier rows)
    agg = s.groupby("product_id").agg(units_chk=("units", "sum"), revenue_usd=("revenue_usd", "sum")).reset_index()
    med = s[~s.price_outlier].groupby("product_id").avg_price_usd.median().rename("median_price_usd").reset_index()
    products = products.merge(agg, on="product_id", how="left").merge(med, on="product_id", how="left")
    assert (products.units == products.units_chk).all(), "comp units do not reconcile with products_clean"
    products = products.drop(columns="units_chk")
    products["revenue_usd"] = products.revenue_usd.round(2)

    # ---- store x week ----
    sw = s.groupby(["store_id", "week_start"]).agg(units=("units", "sum"), revenue_usd=("revenue_usd", "sum"),
                                                   n_products=("product_id", "nunique")).reset_index()
    fl = pd.read_csv(FULL / "store_week_comp_flags.csv", parse_dates=["week_start"])
    fl = fl[fl.comp_B_window][["store_id", "state", "week_start", "comp_yoy"]].rename(columns={"comp_yoy": "yoy_comparable"})
    sw = fl.merge(sw, on=["store_id", "week_start"], how="left")
    sw["revenue_usd"] = sw.revenue_usd.round(2)
    assert len(sw) == len(stores) * 88 and sw.units.notna().all()

    stores.to_csv(OUT / "stores_comp.csv", index=False)
    products.to_csv(OUT / "products_comp.csv", index=False, encoding="utf-8-sig")
    sw[["store_id", "state", "week_start", "units", "revenue_usd", "n_products", "yoy_comparable"]].to_csv(
        OUT / "store_week_comp.csv", index=False)
    s.to_parquet(OUT / "sales_weekly_comp.parquet", index=False)

    full_units = pd.read_csv(FULL / "store_week_comp_flags.csv", usecols=["comp_B_window", "units"])
    print(f"stores {len(stores)}, products {len(products)}, store-weeks {len(sw)}, sales rows {len(s):,}")
    print(f"sales units {s.units.sum():,} ({s.units.sum() / full_units.units.sum():.1%} of all units; "
          f"{s.units.sum() / full_units[full_units.comp_B_window].units.sum():.1%} of Set B store-week units)")
    print(f"price_outlier rows {s.price_outlier.sum():,}; products without non-outlier price "
          f"{products.median_price_usd.isna().sum()}")


if __name__ == "__main__":
    main()
