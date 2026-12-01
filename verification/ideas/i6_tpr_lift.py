"""Idea check 6: temporary price reductions (TPRs) -- how many, how deep, what lift, any post-promo dip,
and does the lift survive subsegment x week fixed effects (controls for seasonality like back-to-school)?
TPR week: chain price >= 10% below the median of the surrounding +-6 weeks (excl. itself) and price recovers."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
pw = pd.read_parquet(OUT / "pw.parquet"); pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "brand", "cat_L1", "segment", "subsegment"])
k = pw.groupby("product_id").agg(w=("units", "size"), ns=("n_stores", "mean"))
core = k[(k.w >= 60) & (k.ns >= 30)].index
c = pw[pw.product_id.isin(core)].copy()
# complete product x week grid so lags are true weeks
weeks = pd.Index(sorted(pw.week_start.unique()))
grid = pd.MultiIndex.from_product([core, weeks], names=["product_id", "week_start"])
c = c.set_index(["product_id", "week_start"]).reindex(grid).reset_index()
c["units"] = c.units.fillna(0); c["p"] = c.p_med
c["p"] = c.groupby("product_id").p.transform(lambda x: x.ffill().bfill())
def ref(x):
    a = x.shift(1).rolling(6, min_periods=3).median(); b = x[::-1].shift(1).rolling(6, min_periods=3).median()[::-1]
    return pd.concat([a, b], axis=1).max(axis=1)
c["ref"] = c.groupby("product_id").p.transform(ref)
c["depth"] = 1 - c.p / c.ref
c["tpr"] = (c.depth >= .10).astype(int)
c = c.merge(pr, on="product_id")
print("core products", c.product_id.nunique(), "| TPR product-weeks share", round(c.tpr.mean(), 3), "| products with any TPR", round(c.groupby("product_id").tpr.max().mean(), 3))
print("TPR depth quantiles:", c.loc[c.tpr == 1, "depth"].quantile([.25, .5, .75]).round(2).tolist())
print("TPR share by cat:", c.groupby("cat_L1").tpr.mean().round(3).to_dict())
c["own"] = c.brand.str.contains("Office Depot|OfficeMax|TUL|Realspace", case=False, na=False)
print("TPR share own brand vs national:", c.groupby("own").tpr.mean().round(3).to_dict())
yr = np.where(c.week_start < "2026-01-01", 2025, 2026); print("TPR share by year:", c.groupby(yr).tpr.mean().round(3).to_dict())
c["lu"] = np.log1p(c.units)
c["pre1"] = c.groupby("product_id").tpr.shift(-1).fillna(0); c["post1"] = c.groupby("product_id").tpr.shift(1).fillna(0)
c["post2"] = c.groupby("product_id").tpr.shift(2).fillna(0)
c["after"] = ((c.post1 == 1) & (c.tpr == 0)).astype(int)        # first week after a TPR ends
c["after2"] = ((c.post2 == 1) & (c.tpr == 0) & (c.post1 == 0)).astype(int)
c["before"] = ((c.pre1 == 1) & (c.tpr == 0)).astype(int)
c["sw"] = c.subsegment.astype(str) + "|" + c.week_start.astype(str)
def fe(df, cols, fes, it=30):
    Z = df[cols].astype(float).copy()
    for _ in range(it):
        for f in fes: Z = Z - Z.groupby(df[f].values).transform("mean")
    return Z
import statsmodels.api as sm
for fes, lab in [(["product_id", "week_start"], "product + week FE"), (["product_id", "sw"], "product + subsegment x week FE")]:
    Z = fe(c, ["lu", "tpr", "before", "after", "after2"], fes)
    m = sm.OLS(Z.lu, Z[["tpr", "before", "after", "after2"]]).fit(cov_type="cluster", cov_kwds={"groups": c.product_id.values})
    print(lab, {k: f"{m.params[k]:.3f} ({m.bse[k]:.3f})" for k in m.params.index})
# elasticity from TPRs only (log price within product, subsegment-week FE)
c["lp"] = np.log(c.p)
Z = fe(c, ["lu", "lp"], ["product_id", "sw"]); m = sm.OLS(Z.lu, Z[["lp"]]).fit(cov_type="cluster", cov_kwds={"groups": c.product_id.values})
print("elasticity, product + subsegment x week FE:", round(m.params.lp, 2), "se", round(m.bse.lp, 2))
# cannibalisation: non-promoted products' units when a sibling in same subsegment is on TPR (share of subsegment revenue on promo)
c["rev_ref"] = c.units * c.p
c["sib_tpr"] = (c.groupby("sw").tpr.transform("sum") - c.tpr) / (c.groupby("sw").tpr.transform("size") - 1).clip(lower=1)
nc = c[c.tpr == 0].reset_index(drop=True)
Z = fe(nc, ["lu", "sib_tpr"], ["product_id", "week_start"]); m = sm.OLS(Z.lu, Z[["sib_tpr"]]).fit(cov_type="cluster", cov_kwds={"groups": nc.product_id.values})
print("non-promoted units vs share of same-subsegment siblings on TPR:", round(m.params.sib_tpr, 3), "se", round(m.bse.sib_tpr, 3))
c.to_parquet(OUT / "i6_tpr_panel.parquet")
