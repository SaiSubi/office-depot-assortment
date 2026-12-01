"""How much does revenue vary across the 227 comp stores, and what lines up with it?
Window: 52 clean weeks 2025-02-03..2026-01-26 (avoids the Aug-2026 duplicate weeks).
Growth: Feb-Jul 2026 vs Feb-Jul 2025 (same weeks, before the duplicated August weeks)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from pathlib import Path
D = Path(__file__).resolve().parents[2] / "analysis" / "data"
sw = pd.read_csv(D / "store_week_comp.csv", parse_dates=["week_start"])
st = pd.read_csv(D / "stores_comp.csv")
cl = pd.read_csv(D / "eda/store_clusters.csv")[["store_id", "cluster_name"]]
w = sw[sw.week_start.between("2025-02-03", "2026-01-26")]
assert w.week_start.nunique() == 52
a = w.groupby("store_id").agg(rev=("revenue_usd", "sum"), units=("units", "sum"), skus=("n_products", "mean"),
                              wk_cv=("revenue_usd", lambda x: x.std() / x.mean())).reset_index()
g25 = sw[sw.week_start.between("2025-02-03", "2025-07-28")].groupby("store_id").revenue_usd.sum()
g26 = sw[sw.week_start.between("2026-02-02", "2026-07-27")].groupby("store_id").revenue_usd.sum()
a["growth"] = a.store_id.map(g26 / g25 - 1)
a = a.merge(st, on="store_id").merge(cl, on="store_id", how="left")
a["n_metro"] = a.groupby("city_metro").store_id.transform("size")
r = a.rev / 1e6
print(f"Annual revenue per store ($M): total {r.sum():.1f}, mean {r.mean():.2f}, median {r.median():.2f}")
print("  min/p10/p25/p75/p90/max:", r.quantile([0, .1, .25, .75, .9, 1]).round(2).tolist())
print(f"  CV {r.std()/r.mean():.2f}; p90/p10 {r.quantile(.9)/r.quantile(.1):.1f}x; max/min {r.max()/r.min():.1f}x")
srt = r.sort_values(ascending=False); n = len(srt)
print(f"  top 20% of stores = {srt.iloc[:n//5].sum()/srt.sum():.0%} of revenue; bottom 20% = {srt.iloc[-n//5:].sum()/srt.sum():.0%}")
print(f"  within-store week-to-week CV (median) {a.wk_cv.median():.2f}")
print(f"  revenue per avg SKU carried: p10/p50/p90 ${(a.rev/a.skus).quantile([.1,.5,.9]).round(0).tolist()}")
print("\nBy state:\n", a.groupby("state").agg(n=("rev", "size"), mean=("rev", "mean"), median=("rev", "median"),
      p10=("rev", lambda x: x.quantile(.1)), p90=("rev", lambda x: x.quantile(.9)), growth=("growth", "median")).div(
      [1, 1e6, 1e6, 1e6, 1e6, 1]).round(2))
print("\nBy cluster:\n", a.groupby("cluster_name").agg(n=("rev", "size"), mean=("rev", "mean"), median=("rev", "median"),
      p10=("rev", lambda x: x.quantile(.1)), p90=("rev", lambda x: x.quantile(.9)), skus=("skus", "mean"), growth=("growth", "median")).div(
      [1, 1e6, 1e6, 1e6, 1e6, 1, 1]).round(2))
a["lrev"] = np.log(a.rev)
print("\nShare of variation in log revenue explained (R2):")
for f in ["C(state)", "C(cluster_name)", "C(state) + C(cluster_name)", "np.log(n_metro) + C(state)", "np.log(skus)",
          "np.log(skus) + C(state) + C(cluster_name)"]:
    print(f"  {smf.ols('lrev ~ ' + f, a).fit().rsquared:.2f}  {f}")
print(f"\nGrowth Feb-Jul 26 vs 25: median {a.growth.median():+.1%}, p10/p90 {a.growth.quantile(.1):+.1%} / {a.growth.quantile(.9):+.1%}")
print("Top 5:\n", a.nlargest(5, "rev")[["store_id", "city_state", "cluster_name", "rev", "skus"]].round(0).to_string(index=False))
print("Bottom 5:\n", a.nsmallest(5, "rev")[["store_id", "city_state", "cluster_name", "rev", "skus"]].round(0).to_string(index=False))
a.to_csv(Path(__file__).with_name("sv1_store_revenue.csv"), index=False)
