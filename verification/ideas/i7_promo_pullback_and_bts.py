"""Idea check 7: (a) did products that lost promo weeks in 2026 lose more volume? (b) is store-level
back-to-school lift persistent across years (i.e., predictable for allocation)?"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
c = pd.read_parquet(OUT / "i6_tpr_panel.parquet")
w25 = (c.week_start >= "2025-02-03") & (c.week_start <= "2025-10-06"); w26 = (c.week_start >= "2026-02-02") & (c.week_start <= "2026-10-05")
c["yr"] = np.select([w25, w26], [2025, 2026], 0); c = c[c.yr > 0]
g = c.groupby(["product_id", "yr"]).agg(u=("units", "sum"), tpr=("tpr", "mean"), sub=("subsegment", "first")).unstack()
g = g[(g[("u", 2025)] > 50) & (g[("u", 2026)] > 0)]
d = pd.DataFrame({"dlu": np.log(g[("u", 2026)] / g[("u", 2025)]), "dtpr": g[("tpr", 2026)] - g[("tpr", 2025)], "sub": g[("sub", 2025)]})
m = smf.ols("dlu ~ dtpr + C(sub)", d).fit(cov_type="HC1")
print(f"products {len(d)}; mean dTPR share {d.dtpr.mean():.3f}; dlog units on dTPR (subsegment FE): {m.params.dtpr:.3f} (se {m.bse.dtpr:.3f})")
print(f"  implied: chain-wide drop in TPR share x coef = {d.dtpr.mean() * m.params.dtpr:.3f} log pts of the {d.dlu.mean():.3f} mean product decline")
# (b) BTS persistence across stores
sw = pd.read_csv(D / "store_week_comp.csv", parse_dates=["week_start"])
def lift(y):
    base = sw[(sw.week_start >= f"{y}-04-01") & (sw.week_start < f"{y}-06-01")].groupby("store_id").revenue_usd.mean()
    bts = sw[(sw.week_start >= f"{y}-07-15") & (sw.week_start < f"{y}-09-01")].groupby("store_id").revenue_usd.mean()
    return np.log(bts / base)
L = pd.concat([lift(2025).rename("l25"), lift(2026).rename("l26")], axis=1)
print("BTS lift (log Jul15-Aug vs Apr-May): 2025 mean/sd", round(L.l25.mean(),3), round(L.l25.std(),3), "| 2026", round(L.l26.mean(),3), round(L.l26.std(),3), "| corr across stores", round(L.corr().iloc[0, 1],3))
st = pd.read_csv(D / "stores_comp.csv")[["store_id", "state"]]; L = L.join(st.set_index("store_id"))
print("  within-state corr:", {s: round(x[["l25", "l26"]].corr().iloc[0, 1], 3) for s, x in L.groupby("state")})
