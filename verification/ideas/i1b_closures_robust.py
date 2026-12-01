"""Idea check 1b: robustness of closure recapture -- longer window, drop wind-down weeks,
units vs revenue, and the closing store's own last-weeks trajectory."""
import numpy as np, pandas as pd
from pathlib import Path
import importlib.util, sys
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"
st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["first_week", "last_week"])
sw = pd.read_csv(D / "full_clean/store_week_comp_flags.csv", parse_dates=["week_start"]); sw = sw[sw.has_sales]
import statsmodels.api as sm
def twfe(df, y, xs, fe=("unit", "ew"), cl="event", iters=60):
    Z = df[[y] + xs].astype(float).copy()
    for _ in range(iters):
        for f in fe: Z = Z - Z.groupby(df[f].values).transform("mean")
    return sm.OLS(Z[y], Z[xs]).fit(cov_type="cluster", cov_kwds={"groups": df[cl].values})
def hav(a, b, c, d):
    p1, p2 = np.radians(a), np.radians(c); dp, dl = p2 - p1, np.radians(d - b)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))
comp = st[st.comp_set != "non-comp"]
closed = st[st.closed_in_period & (st.last_week >= "2025-04-28") & (st.last_week <= "2026-07-13")]
# closing store's own trajectory (index vs weeks -20..-9)
traj = []
for _, c in closed.iterrows():
    e = c.last_week + pd.Timedelta(weeks=1)
    x = sw[(sw.store_id == c.store_id) & (sw.week_start >= e - pd.Timedelta(weeks=20))].copy()
    x["rel"] = (x.week_start - e).dt.days // 7
    base = x[x.rel <= -9].revenue_usd.mean(); x["idx"] = x.revenue_usd / base
    # chain index same weeks
    ch = sw[sw.store_id.isin(comp.store_id)].groupby("week_start").revenue_usd.mean()
    x["chain"] = x.week_start.map(ch) / ch[(ch.index >= e - pd.Timedelta(weeks=20)) & (ch.index < e - pd.Timedelta(weeks=8))].mean()
    traj.append(x[["rel", "idx", "chain"]])
T = pd.concat(traj).groupby("rel")[["idx", "chain"]].mean()
print("closing store revenue index (vs wk -20..-9) / chain index:\n", (T.idx / T.chain).round(2).tail(10).to_dict())
for PRE, POST, outcome in [(20, 20, "revenue_usd"), (20, 20, "units"), (20, 30, "revenue_usd")]:
    stack = []
    for _, c in closed.iterrows():
        e = c.last_week + pd.Timedelta(weeks=1)
        cc = comp.assign(dist=hav(c.lat, c.lng, comp.lat.values, comp.lng.values))
        cc = cc[cc.state == c.state]
        cc = cc.assign(band=pd.cut(cc.dist, [0, 10, 20, 40, 1e4], labels=["0-10", "10-20", "x", "far"]))
        cc = cc[cc.band != "x"]
        w = sw[sw.store_id.isin(cc.store_id) & (sw.week_start >= e - pd.Timedelta(weeks=PRE)) & (sw.week_start < e + pd.Timedelta(weeks=POST))]
        w = w.merge(cc[["store_id", "band"]], on="store_id").assign(event=c.store_id)
        w["rel"] = (w.week_start - e).dt.days // 7
        stack.append(w)
    S = pd.concat(stack); S = S[(S.rel < -5) | (S.rel >= 0)].reset_index(drop=True)   # drop wind-down
    S["y"] = np.log(S[outcome]); S["unit"] = S.event.astype(str) + "_" + S.store_id.astype(str)
    S["ew"] = S.event.astype(str) + "_" + S.week_start.astype(str)
    S["t10"] = ((S.band == "0-10") & (S.rel >= 0)).astype(int); S["t20"] = ((S.band == "10-20") & (S.rel >= 0)).astype(int)
    m = twfe(S, "y", ["t10", "t20"])
    # placebo: within pre only, fake post = rel >= -13
    P = S[S.rel < -5].reset_index(drop=True).copy()
    P["t10"] = ((P.band == "0-10") & (P.rel >= -13)).astype(int); P["t20"] = ((P.band == "10-20") & (P.rel >= -13)).astype(int)
    mp = twfe(P, "y", ["t10", "t20"])
    n10 = S[S.band == "0-10"].groupby("event").store_id.nunique()
    print(f"pre{PRE} post{POST} {outcome}: 0-10mi {m.params.t10:.3f} (se {m.bse.t10:.3f}); 10-20mi {m.params.t20:.3f} ({m.bse.t20:.3f}) | placebo 0-10 {mp.params.t10:.3f} ({mp.bse.t10:.3f}) | events w/ near store {len(n10)}, near stores/event {n10.mean():.1f}")
