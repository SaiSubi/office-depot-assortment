"""Idea check 4b: timing of the collapse in laptops/bags/desks -- abrupt (exit / data break) or gradual?
Monthly revenue and # distinct products and # stores selling, per segment."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units", "revenue_usd"])
pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "segment"])
s = s.merge(pr, on="product_id"); s["m"] = s.week_start.dt.to_period("Q")
segs = ["Computers & Accessories > Laptop Computers", "Office Supplies > Bags & Luggage", "Furniture > Desks",
        "Computers & Accessories > Computer Accessories", "Computers & Accessories > Ink & Toner", "Office Supplies > Filing & Folders"]
x = s[s.segment.isin(segs)].groupby(["segment", "m"]).agg(rev=("revenue_usd", "sum"), prods=("product_id", "nunique"), psw=("units", "size"))
x["rev_k"] = (x.rev / 1e3).round(0)
print(x[["rev_k", "prods", "psw"]].unstack(0).to_string())
tot = s.groupby("m").agg(rev=("revenue_usd", "sum"), prods=("product_id", "nunique"), psw=("units", "size")); print(tot)
