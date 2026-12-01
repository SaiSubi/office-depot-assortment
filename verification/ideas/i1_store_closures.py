"""Idea check 1: store closures as a natural experiment for sales recapture.

When a store closes, how much of its revenue shows up at nearby surviving stores?
Stacked event study: for each closure, comp stores near it (treated, by distance band)
vs comp stores far from it (control, same state, >40 mi from the closing store),
weeks -12..+12 around the closure. Outcome: store weekly revenue.
Reads full_clean/stores_clean.csv and store_week_comp_flags.csv (read only).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "analysis" / "data"
OUT = Path(__file__).resolve().parent / "output"

st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["first_week", "last_week"])
sw = pd.read_csv(D / "full_clean/store_week_comp_flags.csv", parse_dates=["week_start"])
sw = sw[sw.has_sales]


def hav(lat1, lng1, lat2, lng2):
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lng2 - lng1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))




def twfe(df, y, xs, fe=("unit", "ew"), cl="event", iters=50):
    """OLS of y on xs absorbing two sets of fixed effects by alternating projections."""
    import statsmodels.api as sm
    Z = df[[y] + xs].astype(float).copy()
    for _ in range(iters):
        for f in fe:
            Z = Z - Z.groupby(df[f].values).transform("mean")
    return sm.OLS(Z[y], Z[xs]).fit(cov_type="cluster", cov_kwds={"groups": df[cl].values})

comp = st[st.comp_set != "non-comp"].copy()
closed = st[st.closed_in_period & (st.last_week >= "2025-04-28") & (st.last_week <= "2026-07-13")].copy()
print("closures usable (>=12 comp weeks pre and post):", len(closed))

# closed store's pre-closure weekly revenue (weeks -16..-5, avoid wind-down)
rows, stack = [], []
for _, c in closed.iterrows():
    e = c.last_week + pd.Timedelta(weeks=1)        # first week closed
    pre = sw[(sw.store_id == c.store_id) & (sw.week_start >= e - pd.Timedelta(weeks=16)) &
             (sw.week_start < e - pd.Timedelta(weeks=4))].revenue_usd.mean()
    d = hav(c.lat, c.lng, comp.lat.values, comp.lng.values)
    cc = comp.assign(dist=d)
    cc = cc[cc.state == c.state]
    cc["band"] = pd.cut(cc.dist, [0, 5, 10, 20, 40, 1e4], labels=["0-5", "5-10", "10-20", "20-40", "far"])
    cc = cc[cc.band != "20-40"]
    rows.append(dict(store_id=c.store_id, city=c.city, state=c.state, close_week=e, pre_rev=pre,
                     n_0_5=(cc.band == "0-5").sum(), n_5_10=(cc.band == "5-10").sum(),
                     n_10_20=(cc.band == "10-20").sum(), nearest=cc.dist.min()))
    w = sw[sw.store_id.isin(cc.store_id) & (sw.week_start >= e - pd.Timedelta(weeks=12)) &
           (sw.week_start < e + pd.Timedelta(weeks=12))][["store_id", "week_start", "revenue_usd"]]
    w = w.merge(cc[["store_id", "band", "dist"]], on="store_id")
    w["event"] = c.store_id
    w["rel"] = ((w.week_start - e).dt.days // 7).astype(int)
    stack.append(w)

ev = pd.DataFrame(rows)
print(ev.to_string())
S = pd.concat(stack).reset_index(drop=True)
S["post"] = (S.rel >= 0).astype(int)
S["lrev"] = np.log(S.revenue_usd)
S["unit"] = S.event.astype(str) + "_" + S.store_id.astype(str)
S["ew"] = S.event.astype(str) + "_" + S.week_start.dt.strftime("%Y%m%d")
for b in ["0-5", "5-10", "10-20"]:
    S[f"tp_{b.replace('-', '_')}"] = ((S.band == b) & (S.post == 1)).astype(int)

# two-way FE via demeaning within unit and event-week (approximation via OLS with dummies on a sample)
m = twfe(S, "lrev", ["tp_0_5", "tp_5_10", "tp_10_20"])
print(m.params.filter(like="tp_"), "\n", m.bse.filter(like="tp_"))

# placebo: pretend closure 12 weeks earlier using only pre-period weeks
P = S[S.rel < 0].copy().reset_index(drop=True)
P["post"] = (P.rel >= -6).astype(int)
for b in ["0-5", "5-10", "10-20"]:
    P[f"tp_{b.replace('-', '_')}"] = ((P.band == b) & (P.post == 1)).astype(int)
mp = twfe(P, "lrev", ["tp_0_5", "tp_5_10", "tp_10_20"])
print("PLACEBO (fake closure at -6)", mp.params.filter(like="tp_").round(4).to_dict(),
      mp.bse.filter(like="tp_").round(4).to_dict())

# event-study path for 0-10 mi
S["near"] = S.band.isin(["0-5", "5-10"]).astype(int)
for k in range(-12, 12):
    S[f"r{k + 12}"] = ((S.rel == k) & (S.near == 1)).astype(int)
terms = " + ".join(f"r{k + 12}" for k in range(-12, 12) if k != -1)
me = twfe(S[S.band != "10-20"].reset_index(drop=True), "lrev", [f"r{k + 12}" for k in range(-12, 12) if k != -1])
path = pd.DataFrame({"rel": [k for k in range(-12, 12) if k != -1],
                     "coef": [me.params[f"r{k + 12}"] for k in range(-12, 12) if k != -1],
                     "se": [me.bse[f"r{k + 12}"] for k in range(-12, 12) if k != -1]})
print(path.round(3).to_string())

# implied recapture: sum over near stores of (exp(b)-1)*pre revenue of that store / closed store pre revenue
near_pre = S[(S.rel < -4) & S.band.isin(["0-5", "5-10", "10-20"])].groupby(["event", "band"]).apply(
    lambda x: x.groupby("store_id").revenue_usd.mean().sum()).unstack()
b = {k: m.params[f"tp_{k.replace('-', '_')}"] for k in ["0-5", "5-10", "10-20"]}
rec = sum((np.exp(b[k]) - 1) * near_pre[k].fillna(0) for k in b)
ev = ev.set_index("store_id")
ev["recapture_est"] = rec / ev.pre_rev
print("implied recapture rate per closure (pooled coefs):\n", ev.recapture_est.describe())
print("aggregate recapture:", rec.sum() / ev.pre_rev.sum())
ev.to_csv(OUT / "i1_closures.csv")
path.to_csv(OUT / "i1_event_path.csv", index=False)
