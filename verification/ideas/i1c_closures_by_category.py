"""Idea check 1c: closure recapture by category group (which demand follows the customer to the next store?)
+ cross-sectional YoY check with an exposure measure and state/cluster controls."""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["last_week"])
comp = st[st.comp_set != "non-comp"]
closed = st[st.closed_in_period & (st.last_week >= "2025-04-28") & (st.last_week <= "2026-07-13")]
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "revenue_usd"])
pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "segment", "cat_L1"])
s = s.merge(pr, on="product_id")
s["grp"] = np.select([s.segment.eq("Computers & Accessories > Ink & Toner"), s.segment.eq("Computers & Accessories > Printers"),
                      s.cat_L1.eq("Paper"), s.cat_L1.eq("Furniture"), s.cat_L1.isin(["Computers & Accessories", "Electronics"]),
                      s.cat_L1.eq("Breakroom")], ["ink", "printers", "paper", "furniture", "tech_other", "breakroom"], "office_supplies_other")
P = s.groupby(["store_id", "grp", "week_start"]).revenue_usd.sum().reset_index()
def hav(a, b, c, d):
    p1, p2 = np.radians(a), np.radians(c); dp, dl = p2 - p1, np.radians(d - b)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))
def twfe(df, y, xs, fe=("unit", "ew"), cl="event", iters=60):
    Z = df[[y] + xs].astype(float).copy()
    for _ in range(iters):
        for f in fe: Z = Z - Z.groupby(df[f].values).transform("mean")
    return sm.OLS(Z[y], Z[xs]).fit(cov_type="cluster", cov_kwds={"groups": df[cl].values})
bands = []
for _, c in closed.iterrows():
    cc = comp.assign(dist=hav(c.lat, c.lng, comp.lat.values, comp.lng.values)); cc = cc[cc.state == c.state]
    cc = cc.assign(band=pd.cut(cc.dist, [0, 10, 40, 1e4], labels=["near", "x", "far"])); cc = cc[cc.band != "x"]
    bands.append(cc[["store_id", "band"]].assign(event=c.store_id, e=c.last_week + pd.Timedelta(weeks=1)))
B = pd.concat(bands)
for g, Pg in P.groupby("grp"):
    S = Pg.merge(B, on="store_id"); S["rel"] = (S.week_start - S.e).dt.days // 7
    S = S[((S.rel >= -20) & (S.rel < -5)) | ((S.rel >= 0) & (S.rel < 20))].reset_index(drop=True)
    S = S[S.revenue_usd > 0]; S["y"] = np.log(S.revenue_usd)
    S["unit"] = S.event.astype(str) + "_" + S.store_id.astype(str); S["ew"] = S.event.astype(str) + "_" + S.week_start.astype(str)
    S["tn"] = ((S.band == "near") & (S.rel >= 0)).astype(int)
    m = twfe(S, "y", ["tn"]); print(f"{g:<22} near(0-10mi) post-closure log lift {m.params.tn:+.3f} (se {m.bse.tn:.3f})")
# cross-sectional: YoY vs closure exposure = sum of closed-store revenue within 10 mi / own revenue, closures before 2026-02
f = pd.read_csv(OUT / "i3_store_features.csv")
pre = pd.read_csv(OUT / "i1_closures.csv")[["store_id", "pre_rev", "close_week"]]
allc = st[st.closed_in_period & (st.last_week >= "2025-02-03") & (st.last_week < "2026-02-01")]
expo = np.zeros(len(f))
sw = pd.read_csv(D / "full_clean/store_week_comp_flags.csv", parse_dates=["week_start"]); sw = sw[sw.has_sales]
crev = sw[sw.store_id.isin(allc.store_id) & (sw.week_start < "2025-06-01")].groupby("store_id").revenue_usd.mean()
for _, c in allc.iterrows():
    d = hav(c.lat, c.lng, f.lat.values, f.lng.values); near = (d < 10)
    if near.sum() == 0 or c.store_id not in crev: continue
    wts = (1 / d.clip(1)) * near; wts = wts / wts.sum()
    expo += wts * crev[c.store_id]
f["expo"] = expo / f.rev25
print("stores with exposure>0:", (f.expo > 0).sum(), " exposure p50/p90 among exposed:", f.loc[f.expo > 0, "expo"].quantile([.5, .9]).round(2).tolist())
for frm in ["yoy ~ expo + C(state)", "yoy ~ expo + C(state) + C(cluster_name) + np.log(n_metro) + np.log(nn_open.clip(0.5,60))"]:
    r = smf.ols(frm, f).fit(cov_type="HC1"); print(f"{frm}: expo coef {r.params.expo:.3f} (se {r.bse.expo:.3f})  -> recapture ~ coef x 1 (share of closed-store revenue)")
