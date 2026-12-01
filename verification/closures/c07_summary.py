"""c07: headline numbers in one table (reads c02-c04 outputs; re-runs main/twin specs for 0-40 mi totals excl. 663).
Output: output/c07_headline.csv"""
import numpy as np, pandas as pd
from clib import *
rng = np.random.default_rng(3)
S = pd.read_csv(OUT / "c03_event_recapture.csv"); S = S[S.event != 129]
F = pd.read_csv(OUT / "c03_placebo_fake_closures.csv")
def agg(s, bands): return sum((s[f"R_{b}"] * s.cf_wk).sum() for b in bands) / s.cf_wk.sum()
rows = []
for lab, bands in [("0-10", ("0-5", "5-10")), ("0-20", ("0-5", "5-10", "10-20")), ("20-40", ("20-40",)), ("0-40", ("0-5", "5-10", "10-20", "20-40"))]:
    for nm, s in [("main", S), ("main excl.663", S[S.event != 663])]:
        has = s[s[[f"n_{b}" for b in bands]].sum(1) > 0]
        est = agg(has, bands); bs = [agg(has.sample(len(has), replace=True, random_state=i), bands) for i in range(2000)]
        sims = [agg(F.sample(len(has), replace=True, random_state=i), bands) for i in range(2000)]
        rows.append(dict(spec=nm, band=lab, R=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_events=len(has),
                         placebo_lo=np.percentile(sims, 2.5), placebo_hi=np.percentile(sims, 97.5), p_placebo=np.mean(np.array(sims) >= est)))
H = pd.DataFrame(rows); H.to_csv(OUT / "c07_headline.csv", index=False); print(H.round(3).to_string(index=False))
# liquidation size: excess revenue in the final 16 weeks, in weeks of normal revenue
P = pd.read_csv(OUT / "c02_closed_rr_paths.csv"); ev = pd.read_csv(OUT / "c02_events.csv")
sp = ev[(ev.liq_peak_x_base >= 1.5) & ~ev.locator_live].store_id
x = P[P.store_id.isin(sp) & P.rel.between(-16, -1)].groupby("store_id").rr_over_base.apply(lambda s: (s - 1).clip(lower=0).sum())
print(f"liquidation: {len(sp)} stores, onset median {ev.liq_onset_rel.median()} wks, peak median {ev.loc[ev.store_id.isin(sp),'liq_peak_x_base'].median():.1f}x base,"
      f" excess revenue median {x.median():.1f} weeks of normal revenue (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f})")
