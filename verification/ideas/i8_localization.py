"""Idea check 8: is there persistent store x product demand heterogeneity (beyond store size and product
popularity) that a localized assortment could exploit? Split-half reliability (2025 vs 2026 windows) of
the store x product interaction, and how much of it is explained by state / store cluster."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units"])
s["yr"] = np.select([(s.week_start >= "2025-02-03") & (s.week_start <= "2025-10-06"), (s.week_start >= "2026-02-02") & (s.week_start <= "2026-10-05")], [2025, 2026], 0)
s = s[s.yr > 0]
x = s.groupby(["product_id", "store_id", "yr"]).units.sum().unstack(fill_value=0)
cnt = x.groupby(level=0).size(); tot = x.groupby(level=0).sum()
keep = tot[(tot[2025] >= 400) & (tot[2026] >= 400)].index.intersection(cnt[cnt >= 200].index)
x = x.loc[keep]; print("products sold >=400 units each year in >=200 stores:", len(keep))
stores = sorted(s.store_id.unique()); full = pd.MultiIndex.from_product([keep, stores], names=["product_id", "store_id"])
x = x.reindex(full, fill_value=0)
st = pd.read_csv(D / "stores_comp.csv")[["store_id", "state"]].merge(pd.read_csv(D / "eda/store_clusters.csv")[["store_id", "cluster_name"]], on="store_id")
res = {}
for y in [2025, 2026]:
    v = np.log1p(x[y]).rename("v").reset_index()
    for _ in range(20):
        v["v"] -= v.groupby("product_id").v.transform("mean"); v["v"] -= v.groupby("store_id").v.transform("mean")
    res[y] = v.set_index(["product_id", "store_id"]).v
r = pd.concat(res, axis=1).reset_index()
tot_var = np.log1p(x[2025]).var()
print("share of variance of log1p(units) left after product + store effects:", round(r[2025].var() / tot_var, 3))
print("split-half corr of store x product interaction (2025 vs 2026):", round(r[[2025, 2026]].corr().iloc[0, 1], 3))
r = r.merge(st, on="store_id")
for g in ["state", "cluster_name"]:
    fit = r.groupby(["product_id", g])[2025].transform("mean")
    print(f"  share of 2025 interaction explained by product x {g}:", round(fit.var() / r[2025].var(), 3),
          "| predicts 2026 interaction corr:", round(np.corrcoef(fit, r[2026])[0, 1], 3))
# top localized products: biggest state contrasts that persist
ps = r.groupby(["product_id", "state"])[[2025, 2026]].mean().reset_index()
pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "title", "segment"])
ps["both"] = np.sign(ps[2025]) == np.sign(ps[2026]); ps["mag"] = ps[[2025, 2026]].abs().min(axis=1) * ps.both
print(ps.sort_values("mag", ascending=False).head(12).merge(pr, on="product_id")[["state", 2025, 2026, "title"]].round(2).to_string())
