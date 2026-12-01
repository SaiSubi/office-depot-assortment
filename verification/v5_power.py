"""Are exits big enough to measure demand transfer? First-pass exposure regression (slide 82 style), plus a placebo.
Event = all non-dated exits in one subsegment with the same chain exit week E.
  exposure x  = exiting products' share of the store's subsegment revenue, weeks E-27..E-16 (kept apart from the baseline
                window so a lucky/unlucky baseline can't create a fake effect)
  outcome  y  = change in revenue of everything ELSE in the subsegment (incl. new products), weeks E+4..E+15 vs E-15..E-4,
                divided by the store's subsegment revenue in E-15..E-4
  y = tau * x + event fixed effect + control for the store's overall growth.  tau = share of lost revenue that moved
  to other products in the same subsegment (0 = all lost, 1 = all moved). Placebo: same events shifted 26 weeks earlier."""
import pandas as pd, numpy as np, statsmodels.formula.api as smf
D = "analysis/data"; NW = 88
t = pd.read_csv(f"{D}/eda/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_last_week"])
s = pd.read_parquet(f"{D}/sales_weekly_comp.parquet", columns=["week_start","store_id","product_id","revenue_usd"])
s["w"] = ((s.week_start - pd.Timestamp("2025-02-03")).dt.days // 7).astype(int)
t["E"] = (t.eff_last_week - pd.Timestamp("2025-02-03")).dt.days // 7
s = s.merge(t[["product_id","subsegment"]], on="product_id")
stores = np.sort(s.store_id.unique()); si = {v: i for i, v in enumerate(stores)}
def cube(df, key):          # key x store x week revenue, with cumulative sum over weeks
    k = {v: i for i, v in enumerate(df[key].unique())}
    a = np.zeros((len(k), len(stores), NW + 1))
    np.add.at(a, (df[key].map(k).values, df.store_id.map(si).values, df.w.values + 1), df.revenue_usd.values)
    return k, a.cumsum(2)
win = lambda c, i, a, b: c[i, :, min(b, NW - 1) + 1] - c[i, :, max(a, 0)]
ks, cs = cube(s, "subsegment")
ex = t[t.exit_type.isin(["discontinued","replaced","clearance"])]
kp, cp = cube(s[s.product_id.isin(ex.product_id)], "product_id")
tot = np.zeros((len(stores), NW + 1)); np.add.at(tot, (s.store_id.map(si).values, s.w.values + 1), s.revenue_usd.values); tot = tot.cumsum(1)

def build(shift):
    rows = []
    for (sub, E), g in ex.groupby(["subsegment","E"]):
        E = E - shift
        if E - 27 < 0 or E + 15 > NW - 1: continue
        j = ks[sub]; ps = [kp[p] for p in g.product_id if p in kp]
        expo_ex = sum(win(cp, i, E-27, E-16) for i in ps); expo_all = win(cs, j, E-27, E-16)
        pre_all = win(cs, j, E-15, E-4); post_all = win(cs, j, E+4, E+15)
        pre_ex = sum(win(cp, i, E-15, E-4) for i in ps); post_ex = sum(win(cp, i, E+4, E+15) for i in ps)
        tg = (tot[:, E+16] - tot[:, E+4]) / np.maximum(tot[:, E-3] - tot[:, E-15], 1) - 1
        ok = (expo_all > 0) & (pre_all > 0)
        rows.append(pd.DataFrame({"event": f"{sub}|{E}", "seg": sub.split(" > ")[0], "store": stores[ok],
                                  "x": (expo_ex / np.where(expo_all > 0, expo_all, 1))[ok],
                                  "y": (((post_all - post_ex) - (pre_all - pre_ex)) / np.where(pre_all > 0, pre_all, 1))[ok],
                                  "lost": (pre_ex / np.where(pre_all > 0, pre_all, 1))[ok], "growth": tg[ok]}))
    d = pd.concat(rows); return d[d.y.between(d.y.quantile(.005), d.y.quantile(.995))]
d = build(0)
ev = d.groupby("event").x.agg(["mean", "std"])
print(f"events: {d.event.nunique():,}, event x store rows: {len(d):,}")
print("exposure = exiting products' share of a store's subsegment revenue, p50/p75/p90/p99:", d.x.quantile([.5,.75,.9,.99]).round(3).tolist())
print("events where exposure varies meaningfully across stores (std >= 0.05):", int((ev["std"] >= .05).sum()))
def fit(df):   # event fixed effects by demeaning within event (same estimate as event dummies, far faster)
    z = df[["y","x","growth"]] - df.groupby("event")[["y","x","growth"]].transform("mean")
    z["store"] = df.store.values
    m = smf.ols("y ~ x + growth - 1", data=z).fit(cov_type="cluster", cov_kwds={"groups": z.store})
    return m.params.x, m.conf_int().loc["x"].tolist()
for name, df in [("ACTUAL", d), ("PLACEBO (26 weeks earlier)", build(26))]:
    b, ci = fit(df); print(f"{name}: tau = {b:.2f}  (95% CI {ci[0]:.2f} to {ci[1]:.2f}), n = {len(df):,}", flush=True)
print("by top-level category (actual):")
for seg, g in d.groupby("seg"):
    if g.event.nunique() < 15: continue
    b, ci = fit(g); print(f"  {seg:28s} events {g.event.nunique():4d}  tau {b:5.2f}  CI [{ci[0]:.2f}, {ci[1]:.2f}]", flush=True)
