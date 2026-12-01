"""08: one closure, start to finish -- the worked example for the deck.

For every closure with >= 26 weeks of data after it closes, this repeats the main model's logic for that closure
alone, in plain arithmetic instead of a regression:

  normal week   mean weekly revenue (and units) in weeks -30 .. liquidation onset - 1
  neighbors     the 5 nearest same-state stores within 20 mi (same catchment rule as 06)
  comparison    other comp stores in the same metro group (06's METRO), excluding the closed store, its
                catchment and buffer, and any store closing within +-52 weeks
  gap_jt        neighbor j's log revenue in week t minus its own baseline (weeks <= -11),
                minus the same change for the average comparison store
  extra $       sum_j normal_j * (exp(gap_jt) - 1)        recapture_t = extra $ / closed store's normal week

Usage: python 08_example_closure.py [store_id]   (the deck uses 945, Fresno: steady-state recapture 28%)
Prints a ranking of candidates and writes output/08_example_<store>.csv (weekly path) for the chosen one.
The pooled regression in 06 remains the result; this is an illustration of what it measures.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
src = (HERE / "06_recapture.py").read_text().split("def table(")[0]       # reuse 06's setup, skip its main run
rec = {"__file__": str(HERE / "06_recapture.py")}
exec(compile(src, "06_recapture.py", "exec"), rec)
WEEKS, SID, METRO, COMP, DIST, STATE, real = (rec[k] for k in ("WEEKS", "SID", "METRO", "COMP", "DIST", "STATE", "real"))
R_IDX, R_COL, ONSET, AUG, level, catchments = (rec[k] for k in ("R_IDX", "R_COL", "ONSET", "AUG", "level", "catchments"))

w = pd.read_parquet(HERE / "output/01_store_week.parquet")
REV = w.pivot(index="week_start", columns="store_id", values="revenue_usd").reindex(index=WEEKS, columns=SID).to_numpy(float, copy=True)
UNI = w.pivot(index="week_start", columns="store_id", values="units").reindex(index=WEEKS, columns=SID).to_numpy(float, copy=True)
REV[AUG] = np.nan; UNI[AUG] = np.nan
LOG = np.log(np.where(REV > 0, REV, np.nan))
wk = np.arange(len(WEEKS))

rows, paths = [], {}
for k in range(len(R_COL)):
    c, ci, on = R_COL[k], R_IDX[k], ONSET[k]
    (catch, buf), = catchments([c], [ci], 5)
    if len(catch) == 0 or ci + 26 >= len(WEEKS):
        continue
    rel = wk - ci
    closing_soon = [R_COL[j] for j in range(len(R_COL)) if j != k and abs(R_IDX[j] - ci) <= 52]
    cmp_ = np.where(COMP & (METRO == METRO[c]))[0]
    cmp_ = np.setdiff1d(cmp_, np.r_[c, catch, buf, closing_soon].astype(int))
    if len(cmp_) < 5:
        continue
    base = (rel <= -11) & (rel >= -40)
    L0 = level(REV, c, ci, on); U0 = level(UNI, c, ci, on)
    Lj = np.array([level(REV, j, ci, on) for j in catch])
    if not (np.isfinite(L0) and np.isfinite(Lj).all()):
        continue
    cmp_dev = LOG[:, cmp_] - np.nanmean(LOG[base][:, cmp_], axis=0)
    cmp_t = np.nanmean(cmp_dev, axis=1)
    gap = (LOG[:, catch] - np.nanmean(LOG[base][:, catch], axis=0)) - cmp_t[:, None]
    extra = np.where(AUG, np.nan, np.nansum(Lj * (np.exp(gap) - 1), axis=1))     # dropped Aug-2026 weeks stay blank, not $0
    recap = extra / L0
    def avg(a, b):
        m = (rel >= a) & (rel <= b) & np.isfinite(gap).all(1)
        return recap[m].mean(), m.sum()
    pre, npre = avg(-20, -11); liq, _ = avg(-10, -1); hang, _ = avg(0, 12); stdy, nst = avg(13, 26)
    rows.append(dict(store_id=SID[c], city=real.city[k], metro=METRO[c], close_week=WEEKS[ci].date(),
                     normal_week_rev=L0, normal_week_units=U0, neighbors_rev=Lj.sum(), dose=L0 / Lj.sum(),
                     n_comparison=len(cmp_), max_neighbor_mi=DIST[c, catch].max(),
                     pre=pre, liquidation=liq, hangover=hang, steady=stdy, steady_weeks=nst,
                     other_closures_within_52wk_in_metro=sum(METRO[x] == METRO[c] for x in closing_soon)))
    paths[SID[c]] = pd.DataFrame(dict(week=WEEKS, rel=rel, closed_rev=REV[:, c], closed_units=UNI[:, c],
                                      closed_units_x_normal=UNI[:, c] / U0, neighbors_rev=np.where(AUG, np.nan, np.nansum(REV[:, catch], 1)),
                                      neighbors_extra_usd=extra, recapture_share=recap, comparison_change=cmp_t))

res = pd.DataFrame(rows).sort_values("steady", ascending=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))

pick = int(sys.argv[1]) if len(sys.argv) > 1 else None
if pick in paths:
    p = paths[pick]; p = p[(p.rel >= -20) & (p.rel <= 30)]
    p.to_csv(HERE / f"output/08_example_{pick}.csv", index=False)
    print(p.round(3).to_string(index=False))
