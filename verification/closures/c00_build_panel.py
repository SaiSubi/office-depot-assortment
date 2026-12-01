"""c00: store x week x category-group panel for ALL 290 stores from raw sales (closed stores are not in the comp tables).
Also a store-week price index vs the national median price of the same product-week (clearance markdown detector).
Output: output/c00_store_week_grp.parquet, output/c00_store_week.parquet
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; RAW = ROOT / "raw data"; OUT = Path(__file__).resolve().parent / "output"
p = pd.read_parquet(RAW / "products", columns=["product_id", "category_path"])
L = p.category_path.str.split(" > ")
l1, l2 = L.str[0], L.str[1].fillna("")
p["grp"] = np.select([l2.eq("Ink & Toner"), l2.eq("Printers"), l1.eq("Paper"), l1.eq("Furniture"),
                      l1.isin(["Computers & Accessories", "Electronics"]), l1.isin(["Breakroom", "Cleaning"])],
                     ["ink_toner", "printers", "paper", "furniture", "tech_other", "breakroom_clean"], "supplies_other")
print(p.grp.value_counts())
s = pd.read_parquet(RAW / "sales_weekly", columns=["week_start", "store_id", "product_id", "units", "revenue_usd", "avg_price_usd"])
s["store_id"] = s.store_id.astype(int); s["week_start"] = pd.to_datetime(s.week_start)
s["product_id"] = s.product_id.astype("category")
print(len(s))
nat = s.groupby(["product_id", "week_start"], observed=True).avg_price_usd.median().rename("nat_p")
s = s.join(nat, on=["product_id", "week_start"])
s["nat_rev"] = s.units * s.nat_p
s = s.merge(p[["product_id", "grp"]].astype({"product_id": s.product_id.dtype}), on="product_id", how="left")
s["grp"] = s.grp.fillna("supplies_other")
g = s.groupby(["store_id", "week_start", "grp"], observed=True)[["units", "revenue_usd", "nat_rev"]].sum().reset_index()
g.to_parquet(OUT / "c00_store_week_grp.parquet", index=False)
w = s.groupby(["store_id", "week_start"], observed=True).agg(units=("units", "sum"), revenue_usd=("revenue_usd", "sum"),
                                                            nat_rev=("nat_rev", "sum"), n_products=("product_id", "nunique")).reset_index()
w["price_idx"] = w.revenue_usd / w.nat_rev
w.to_parquet(OUT / "c00_store_week.parquet", index=False)
print(w.describe())
