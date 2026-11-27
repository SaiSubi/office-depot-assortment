"""07: what a closing store looks like before it shuts -- liquidation timing, size and stock-up, in UNITS.

Revenue in this dataset = units x the posted national price (99.9% of rows), so clearance discounts are invisible and
liquidation 'revenue' is overstated; units are the honest measure of the closing-sale volume.
For every verified closure with >= 6 clean weeks before its liquidation starts:
  onset       weeks before collapse that the sales run-up starts (from 03_closure_events, -10 if not detected)
  peak        highest 3-week average of units vs normal (both relative to same-state comp stores >= 40 mi away)
  extra units units sold during liquidation above what the store would normally have sold, in weeks of normal sales
Outputs: output/07_liquidation.csv, output/07_liquidation.txt
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent / "output"
WEEKS = pd.date_range("2024-10-07", "2026-10-05", freq="W-MON"); T = len(WEEKS)
AUG = np.asarray((WEEKS >= "2026-08-03") & (WEEKS <= "2026-08-31"))


def hav(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dp, dl = p2 - p1, np.radians(np.asarray(lng2) - lng1)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


st = pd.read_csv(ROOT / "analysis/data/full_clean/stores_clean.csv")
ev = pd.read_csv(OUT / "03_closure_events.csv", parse_dates=["close_week"])
real = ev[~ev.locator_live]
w = pd.read_parquet(OUT / "01_store_week.parquet")
U = w.pivot(index="week_start", columns="store_id", values="units").reindex(index=WEEKS, columns=st.store_id).values.astype(float)
U[AUG] = np.nan
col = {s: i for i, s in enumerate(st.store_id)}
comp_open = ((st.comp_set != "non-comp") & ~st.store_id.isin(real.store_id)).values

rows = []
for r in real.itertuples():
    c = col[r.store_id]; e = WEEKS.get_loc(r.close_week); rel = np.arange(T) - e
    onset = int(r.liq_onset_rel) if pd.notna(r.liq_onset_rel) else -10
    pre = (rel >= -30) & (rel < onset) & np.isfinite(U[:, c])
    far = np.where(comp_open & (st.state.values == r.state) & (hav(r.lat, r.lng, st.lat.values, st.lng.values) >= 40)
                   & np.isfinite(U[(rel >= -30) & (rel <= -1)]).all(0))[0]
    if pre.sum() < 6 or len(far) < 5:
        continue
    idx = (U[:, far] / U[pre][:, far].mean(0)).mean(1)          # far-store index: season, trend
    cf = U[pre, c].mean() * idx / idx[pre].mean()                 # what the store would normally have sold
    liq = (rel >= onset) & (rel <= -1) & np.isfinite(U[:, c])
    ratio = pd.Series(U[:, c] / cf)[liq].rolling(3, min_periods=2).mean()
    rows.append(dict(store_id=r.store_id, city=r.city, state=r.state, close_week=r.close_week.date(), onset_weeks_before=-onset,
                     peak_units_x_normal=ratio.max(), extra_units_in_weeks_of_normal=np.nansum(U[liq, c] - cf[liq]) / U[pre, c].mean()))
L = pd.DataFrame(rows); L.to_csv(OUT / "07_liquidation.csv", index=False)
q = lambda s: f"median {s.median():.1f} (IQR {s.quantile(.25):.1f}-{s.quantile(.75):.1f})"
txt = (f"closures with a clean pre-period: {len(L)} of {len(real)}\n"
       f"liquidation starts: {q(L.onset_weeks_before)} weeks before the store's sales collapse\n"
       f"peak volume: {q(L.peak_units_x_normal)} x normal units (3-week average)\n"
       f"extra units sold during liquidation: {q(L.extra_units_in_weeks_of_normal)} weeks of normal sales")
(OUT / "07_liquidation.txt").write_text(txt); print(txt)
