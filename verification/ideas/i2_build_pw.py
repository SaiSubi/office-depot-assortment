"""Idea check 2 (build): product x week chain aggregates and cross-store price dispersion,
plus product x store totals. Writes to verification/ideas/output (read-only on inputs)."""
import numpy as np, pandas as pd, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
t = time.time()
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units", "revenue_usd", "price_outlier"])
s = s[~s.price_outlier].drop(columns="price_outlier")
print("loaded", len(s), time.time() - t)
s["p"] = s.revenue_usd / s.units
s["lp"] = np.log(s.p)
g = s.groupby(["product_id", "week_start"])
pw = g.agg(units=("units", "sum"), rev=("revenue_usd", "sum"), n_stores=("store_id", "size"),
           lp_sd=("lp", "std"), p_min=("p", "min"), p_med=("p", "median"), p_max=("p", "max")).reset_index()
pw.to_parquet(OUT / "pw.parquet"); print("pw", len(pw), time.time() - t)
ps = s.groupby(["product_id", "store_id"]).agg(units=("units", "sum"), rev=("revenue_usd", "sum"), weeks=("units", "size")).reset_index()
ps.to_parquet(OUT / "ps.parquet"); print("ps", len(ps), time.time() - t)
# state x product x week price (zone pricing?)
st = pd.read_csv(D / "stores_comp.csv")[["store_id", "state"]]
s = s.merge(st, on="store_id")
spw = s.groupby(["product_id", "week_start", "state"]).agg(units=("units", "sum"), rev=("revenue_usd", "sum")).reset_index()
spw.to_parquet(OUT / "spw.parquet"); print("spw", len(spw), time.time() - t)
