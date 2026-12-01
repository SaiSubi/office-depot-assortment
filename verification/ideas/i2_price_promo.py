"""Idea check 2: is there usable price variation (promotions / markdowns) for promo-lift or elasticity work?"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
pw = pd.read_parquet(OUT / "pw.parquet"); pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "brand", "cat_L1", "segment", "median_price_usd", "n_stores"])
pw["p"] = pw.rev / pw.units
# focus: products sold in >=100 stores per week on average & >= 60 weeks
k = pw.groupby("product_id").agg(w=("units", "size"), ns=("n_stores", "mean"), rev=("rev", "sum"))
core = k[(k.w >= 60) & (k.ns >= 50)].index
print("core products:", len(core), "share of revenue:", round(k.loc[core, "rev"].sum() / k.rev.sum(), 3))
c = pw[pw.product_id.isin(core)].sort_values(["product_id", "week_start"]).copy()
# 1) cross-store dispersion within product-week (national vs local pricing)
print("cross-store sd of log price within product-week: median", round(c.lp_sd.median(), 4), " p90", round(c.lp_sd.quantile(.9), 4))
print("share product-weeks where min store price <= 0.9 * median:", round((c.p_min <= .9 * c.p_med).mean(), 3))
# 2) over-time: regular price = rolling 13-week max of median store price
c["reg"] = c.groupby("product_id").p_med.transform(lambda x: x.rolling(13, min_periods=1, center=True).max())
c["disc"] = 1 - c.p_med / c.reg
for th in [.05, .10, .20, .30]:
    print(f"share of core product-weeks with median price >= {int(th*100)}% below 13wk-max:", round((c.disc >= th).mean(), 3))
pp = c.groupby("product_id").disc.apply(lambda x: (x >= .1).any())
print("share of core products with >=1 week 10%+ off:", round(pp.mean(), 3))
# within-product time sd of log median price
c["lpm"] = np.log(c.p_med)
print("within-product sd of log weekly median price: median", round(c.groupby("product_id").lpm.std().median(), 4))
# 3) are deep-discount weeks synchronous across products (chain-wide events)?
wk = c.groupby("week_start").apply(lambda x: (x.disc >= .1).mean())
print("weekly share of core products 10%+ off: min/median/max", round(wk.min(),3), round(wk.median(),3), round(wk.max(),3))
print(wk.sort_values(ascending=False).head(8).round(3).to_dict())
# 4) quick elasticity: log units ~ log price | product FE + week FE, demeaned
c["lu"] = np.log(c.units / c.n_stores.clip(lower=1))   # per-store units, avoids coverage changes
c["lu_tot"] = np.log(c.units)
c = c.merge(pr[["product_id", "cat_L1"]], on="product_id")
def fe2(df, cols, a="product_id", b="week_start", it=30):
    Z = df[cols].copy()
    for _ in range(it):
        Z = Z - Z.groupby(df[a].values).transform("mean"); Z = Z - Z.groupby(df[b].values).transform("mean")
    return Z
Z = fe2(c, ["lu", "lpm", "lu_tot"])
b = (Z.lu * Z.lpm).sum() / (Z.lpm ** 2).sum(); b2 = (Z.lu_tot * Z.lpm).sum() / (Z.lpm ** 2).sum()
print(f"pooled FE elasticity (units per selling store): {b:.2f}; total units: {b2:.2f}")
for cat, g in c.groupby("cat_L1"):
    if g.product_id.nunique() < 50: continue
    Z = fe2(g.reset_index(drop=True), ["lu", "lpm"])
    print(f"  {cat:<30} n_prod={g.product_id.nunique():5d} elasticity={(Z.lu*Z.lpm).sum()/(Z.lpm**2).sum():.2f} price-sd={Z.lpm.std():.3f}")
# 5) promo lift: weeks 10%+ off vs product's non-promo weeks (event-style)
c["promo"] = (c.disc >= .10).astype(int)
Z = fe2(c, ["lu", "promo"]); print("promo-week lift (log units/store):", round((Z.lu * Z.promo).sum() / (Z.promo ** 2).sum(), 3))
c.to_parquet(OUT / "i2_core_pw.parquet")
