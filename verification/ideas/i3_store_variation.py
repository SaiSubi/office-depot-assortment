"""Idea check 3: how much do comp stores differ, and what explains level and 2025->2026 change?
Location features from the data only: state, metro size (# stores in metro), within-chain neighbours,
distance to nearest store closed in the window (recapture exposure), store cluster."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
sw = pd.read_csv(D / "store_week_comp.csv", parse_dates=["week_start"])
st = pd.read_csv(D / "stores_comp.csv"); full = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["last_week"])
cl = pd.read_csv(D / "eda/store_clusters.csv")[["store_id", "cluster_name"]]
def hav(a, b, c, d):
    p1, p2 = np.radians(a), np.radians(c); dp, dl = p2 - p1, np.radians(d - b)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))
M = hav(st.lat.values[:, None], st.lng.values[:, None], full.lat.values[None], full.lng.values[None])
openm = (full.exit_type == "open at data end").values
closedm = full.closed_in_period.values & (full.last_week >= "2025-02-03").values
M[M < 0.01] = np.inf  # self
st["nn_open"] = np.where(openm, M, np.inf).min(1)
st["n10_open"] = (np.where(openm, M, np.inf) < 10).sum(1)
st["d_closed"] = np.where(closedm, M, np.inf).min(1)
st["n_metro"] = st.groupby("city_metro").store_id.transform("size")
m25 = sw[(sw.week_start >= "2025-02-03") & (sw.week_start <= "2025-10-06")]
m26 = sw[(sw.week_start >= "2026-02-02") & (sw.week_start <= "2026-10-05")]
st = st.merge(m25.groupby("store_id").revenue_usd.mean().rename("rev25"), on="store_id").merge(
    m26.groupby("store_id").revenue_usd.mean().rename("rev26"), on="store_id").merge(cl, on="store_id", how="left")
st["yoy"] = np.log(st.rev26 / st.rev25); st["lrev"] = np.log(st.rev25)
print("store avg weekly revenue 2025: p10/p50/p90", st.rev25.quantile([.1, .5, .9]).round(0).tolist(), " CV", round(st.rev25.std() / st.rev25.mean(), 2))
print("YoY log change: mean", round(st.yoy.mean(), 3), " sd", round(st.yoy.std(), 3), " p10/p90", st.yoy.quantile([.1, .9]).round(3).tolist())
print("YoY by state:", st.groupby("state").yoy.agg(["mean", "std", "size"]).round(3).to_dict("index"))
st["near_closed"] = pd.cut(st.d_closed, [0, 5, 10, 20, 1e4], labels=["0-5", "5-10", "10-20", ">20"])
print("YoY by distance to nearest closed store:", st.groupby("near_closed", observed=True).yoy.agg(["mean", "size"]).round(3).to_dict("index"))
for f in ["C(state)", "C(state) + np.log(n_metro) + np.log(nn_open.clip(0.5, 60)) + n10_open",
          "C(state) + np.log(n_metro) + np.log(nn_open.clip(0.5, 60)) + n10_open + C(cluster_name)"]:
    print("level   R2", round(smf.ols("lrev ~ " + f, st).fit().rsquared, 3), "|", f)
for f in ["C(state)", "C(state) + lrev", "C(state) + lrev + np.log(d_closed.clip(0.5, 100))",
          "C(state) + lrev + np.log(d_closed.clip(0.5, 100)) + np.log(n_metro) + np.log(nn_open.clip(0.5,60)) + C(cluster_name)"]:
    r = smf.ols("yoy ~ " + f, st).fit(); print("yoy     R2", round(r.rsquared, 3), "|", f)
print(r.summary().tables[1])
# persistence: store weekly revenue share in 2025 vs 2026 (rank stability)
print("corr(log rev25, log rev26):", round(np.corrcoef(st.lrev, np.log(st.rev26))[0, 1], 3))
st.to_csv(OUT / "i3_store_features.csv", index=False)
