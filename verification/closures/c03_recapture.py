"""c03: main recapture estimate (ratio DiD per closure, stacked), event-time path, bootstrap CI,
leave-one-closure-out, randomization placebo (fake closures of open stores), within-pre placebo, twin-control
robustness, window/overlap robustness, and a stacked log-revenue TWFE regression for comparison.
Recapture_e(band) = sum_k incremental weekly revenue of neighbour k (vs same-state far-control index, pre = wk -26..-13,
post = wk 0..25) / closed store's counterfactual weekly revenue (its pre-period share of the control index x post index).
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from clib import *

rng = np.random.default_rng(7)
st, ev, real, W = load()
use = ev[~ev.locator_live & (ev.n_pre_win >= 5) & (ev.post_weeks_avail >= 8) & ((ev.n_0_5 + ev.n_5_10 + ev.n_10_20 + ev.n_20_40) >= 1)]
print("events entering estimation:", len(use), use.store_id.tolist())


def run(events, **kw):
    S, N, P = [], [], []
    for r in events.itertuples():
        out = event_calc(W, st, real, r, closed_series(r), **kw)
        if out is None:
            print("  skipped", r.store_id); continue
        s, n, p = out; S.append(s); N += n; P.append(p)
    return pd.DataFrame(S), pd.DataFrame(N), pd.concat(P)


def agg(S, bands=("0-5", "5-10", "10-20")):
    """ratio of sums: total incremental neighbour $ / total counterfactual closed $"""
    num = sum((S[f"R_{b}"] * S.cf_wk).sum() for b in bands)
    return num / S.cf_wk.sum()


def boot(S, bands, B=2000):
    idx = np.arange(len(S)); vals = []
    for _ in range(B):
        s = S.iloc[rng.choice(idx, len(idx))]; vals.append(agg(s, bands))
    return np.percentile(vals, [2.5, 97.5]), np.std(vals)


S, N, P = run(use)
main = S[S.event != 129]
main_ev = use[use.store_id.isin(main.event)]   # main sample: >=6 clean pre weeks (129 Garland has 5) -> sensitivity
S.to_csv(OUT / "c03_event_recapture.csv", index=False); N.to_csv(OUT / "c03_neighbour_effects.csv", index=False)
res = []
def report(name, S_, bands):
    est = agg(S_, bands); ci, se = boot(S_, bands)
    nev = int((S_[[f"n_{b}" for b in bands]].sum(1) > 0).sum())
    res.append(dict(spec=name, bands="+".join(bands), est=est, se=se, lo=ci[0], hi=ci[1], n_events_with_nb=nev,
                    n_events=len(S_), mean_of_ratios=S_[[f"R_{b}" for b in bands]].sum(1)[S_[[f"n_{b}" for b in bands]].sum(1) > 0].mean()))
    print(f"{name:<45} {'+'.join(bands):<18} R={est:+.3f} (se {se:.3f}) 95%CI [{ci[0]:+.3f},{ci[1]:+.3f}] events w/ nb={nev}")

for bands in [("0-5",), ("5-10",), ("10-20",), ("20-40",), ("0-5", "5-10"), ("0-5", "5-10", "10-20"), ("0-5", "5-10", "10-20", "20-40")]:
    report("MAIN (n_pre>=6)", main, bands)
report("incl. Garland (5 pre wks)", S, ("0-5", "5-10", "10-20"))
# 663 Houston: its pre-window (Feb-Mar 2025, after the 67 overlap drop) sits in a Houston-wide dip (all 29 Houston
# stores -15..-25% vs rest of TX, fewer SKUs selling, Feb-May 2025) -> metro shock, not recapture
for bands in [("0-5", "5-10"), ("0-5", "5-10", "10-20"), ("20-40",)]:
    report("MAIN excl. 663 (Houston metro dip)", main[main.event != 663], bands)
x = main.assign(R010=main[["R_0-5", "R_5-10"]].sum(1), R020=main[["R_0-5", "R_5-10", "R_10-20"]].sum(1))
print("median per-event R0-10 (events w/ nb):", x.loc[x[["n_0-5", "n_5-10"]].sum(1) > 0, "R010"].median(),
      " R0-20:", x.loc[x[["n_0-5", "n_5-10", "n_10-20"]].sum(1) > 0, "R020"].median())

# per-neighbour % lift by band (mean, se across neighbour-events, clustered roughly by event via bootstrap)
Nm = N[N.event.isin(main.event)]
print("\nper-neighbour % revenue lift by band (mean over neighbour-events):")
for b in BLAB:
    x = Nm[Nm.band == b]
    ev_means = x.groupby("event").lift.mean()
    bs = [ev_means.sample(len(ev_means), replace=True, random_state=i).mean() for i in range(1000)]
    print(f"  {b:<6} n_pairs={len(x):3d} events={x.event.nunique():2d} lift={x.lift.mean():+.3f} (event-boot se {np.std(bs):.3f})  share-of-closed per neighbour={x.share.mean():+.3f}")

# leave-one-closure-out
loo = []
for e_ in main.event:
    loo.append(dict(drop=e_, R_0_20=agg(main[main.event != e_]), R_0_10=agg(main[main.event != e_], ("0-5", "5-10"))))
loo = pd.DataFrame(loo); loo.to_csv(OUT / "c03_loo.csv", index=False)
print("\nLOO 0-20mi:", loo.R_0_20.describe().round(3).to_dict()); print("LOO 0-10mi:", loo.R_0_10.describe().round(3).to_dict())
print("per-event R_0-20:\n", main.assign(R020=main[["R_0-5", "R_5-10", "R_10-20"]].sum(1))[["event", "state", "close_week", "n_0-5", "n_5-10", "n_10-20", "n_20-40", "R020", "R_20-40", "cf_wk"]].round(3).to_string(index=False))

# event-time path (ratio of sums across events, weighted by closed-store cf), bands 0-20
Pm = P[P.event.isin(main.event)].merge(main[["event", "cf_wk"]], on="event")
Pm["near"] = np.where(Pm.band.isin(["0-5", "5-10"]), "0-10", np.where(Pm.band == "10-20", "10-20", "20-40"))
ev_path = Pm.groupby(["near", "event", "rel"]).contrib.sum().reset_index().merge(main[["event", "cf_wk"]], on="event")
path = ev_path.groupby(["near", "rel"]).apply(lambda x: pd.Series({"recapture_share": np.average(x.contrib, weights=x.cf_wk), "n_events": len(x)})).reset_index()
path.to_csv(OUT / "c03_event_path.csv", index=False)
pv = path.pivot(index="rel", columns="near", values="recapture_share")
binned = pv.groupby(pd.cut(pv.index, [-41, -33, -27, -20, -13, -9, -5, -1, 3, 7, 12, 18, 25])).mean().round(3)
print("\nevent-time path, recapture share (binned):\n", binned)

# within-pre placebo: pre = wk -40..-27 (fake closure at -26), post = wk -26..-13 (true pre window)
Sp, _, _ = run(use[use.pre_weeks_avail >= 40], pre=(-40, -27), post=(-26, -13))
if len(Sp):
    Sp = Sp[Sp.event != 129]
    for bands in [("0-5", "5-10"), ("0-5", "5-10", "10-20")]:
        report("PLACEBO within-pre (fake close at -26)", Sp, bands)

# robustness: twins, windows, no overlap adjustment, control distance
for name, kw in [("twin controls (5 best pre-shape)", dict(twins=5)), ("pre -30..-17 (longer wind-down excl.)", dict(pre=(-30, -17))),
                 ("post 0..12 (short run)", dict(post=(0, 12))), ("post 13..25 (longer run)", dict(post=(13, 25))),
                 ("no overlap adjustment", dict(contam=False)), ("controls >60 mi", dict(ctrl_min=60)), ("ring controls 30-80 mi", dict(ctrl_min=30, ctrl_max=80)), ("metro ring controls 25-50 mi", dict(ctrl_min=25, ctrl_max=50, max_band=25))]:
    Sr, _, _ = run(main_ev, **kw)
    report(name, Sr, ("0-5", "5-10", "10-20")); report(name, Sr, ("0-5", "5-10"))
    report(name + " excl.663", Sr[Sr.event != 663], ("0-5", "5-10", "10-20")); report(name + " excl.663", Sr[Sr.event != 663], ("0-5", "5-10"))
pd.DataFrame(res).to_csv(OUT / "c03_recapture_summary.csv", index=False)

# randomization placebo: fake closures of open stores at real closure dates
print("\nrandomization placebo ...")
cand = st[(st.comp_set != "non-comp") & ~st.store_id.isin(ev.store_id)]
fake = []
for i in range(300):
    r = main.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
    pool = cand[cand.state == r.state]
    # not within 20 mi of a real closure
    far = np.ones(len(pool), bool)
    for o in real.itertuples():
        far &= hav(o.lat, o.lng, pool.lat.values, pool.lng.values) >= 20
    pool = pool[far]
    f = pool.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
    foc = pd.Series(dict(store_id=f.store_id, lat=f.lat, lng=f.lng, state=f.state, close_week=r.close_week))
    out = event_calc(W, st, real, foc, W[f.store_id].copy())   # the fake store's own revenue as 'closed' revenue
    if out is None: continue
    s, _, _ = out; fake.append(s)
F = pd.DataFrame(fake); F.to_csv(OUT / "c03_placebo_fake_closures.csv", index=False)
F["R020"] = F[["R_0-5", "R_5-10", "R_10-20"]].sum(1); F["R010"] = F[["R_0-5", "R_5-10"]].sum(1)
# distribution of 17-event pooled means
k = len(main); sims = []
for _ in range(2000):
    s = F.sample(k, replace=True, random_state=int(rng.integers(1e9))); sims.append([agg(s), agg(s, ("0-5", "5-10"))])
sims = np.array(sims)
print(f"fake closures: n={len(F)} single-event R0-20 mean {F.R020.mean():+.3f} sd {F.R020.std():.3f}; R0-10 mean {F.R010.mean():+.3f} sd {F.R010.std():.3f}")
print(f"pooled {k}-event placebo R0-20: mean {sims[:,0].mean():+.3f}, 95% band [{np.percentile(sims[:,0],2.5):+.3f},{np.percentile(sims[:,0],97.5):+.3f}]; "
      f"p(placebo >= actual {agg(main):.3f}) = {(sims[:,0] >= agg(main)).mean():.3f}")
print(f"pooled R0-10: placebo 95% band [{np.percentile(sims[:,1],2.5):+.3f},{np.percentile(sims[:,1],97.5):+.3f}]; p = {(sims[:,1] >= agg(main, ('0-5','5-10'))).mean():.3f}")

# stacked TWFE log-revenue regression (event x store FE, event x week FE), wind-down weeks dropped
rows = []
for r in main_ev.itertuples():
    e = r.close_week
    d = pd.Series(hav(r.lat, r.lng, st.lat.values, st.lng.values), index=st.store_id.values)
    nb = set(N[(N.event == r.store_id)].store_id)
    sm_ = st.set_index("store_id").state.eq(r.state)
    for k in d.index[sm_ & (d.index != r.store_id) & ((d >= 40) | d.index.isin(nb))]:
        y = W[k]; relw = (W.index - e).days // 7
        m = ((relw >= -26) & (relw <= -13)) | ((relw >= 0) & (relw <= 25))
        yy = y[m].dropna()
        if len(yy) < 10: continue
        band = "ctrl" if d[k] >= 40 else BLAB[[i for i, (lo, hi) in enumerate(BANDS) if lo <= d[k] < hi][0]]
        rows.append(pd.DataFrame({"event": r.store_id, "store": k, "band": band, "week": yy.index, "rel": (yy.index - e).days // 7, "y": np.log(yy.values)}))
R = pd.concat(rows).reset_index(drop=True)
R["unit"] = R.event.astype(str) + "_" + R.store.astype(str); R["ew"] = R.event.astype(str) + "_" + R.week.astype(str)
xs = []
for b in BLAB:
    c = "t_" + b.replace("-", "_"); R[c] = ((R.band == b) & (R.rel >= 0)).astype(float); xs.append(c)
Z = R[["y"] + xs].copy()
for _ in range(60):
    for f in ["unit", "ew"]:
        Z = Z - Z.groupby(R[f].values).transform("mean")
m = sm.OLS(Z.y, Z[xs]).fit(cov_type="cluster", cov_kwds={"groups": R.event.values})
print("\nstacked TWFE log revenue (clustered by event):"); print(pd.DataFrame({"coef": m.params, "se": m.bse}).round(4))
R2 = R[R.event != 663].reset_index(drop=True); Z = R2[["y"] + xs].copy()
for _ in range(60):
    for f in ["unit", "ew"]:
        Z = Z - Z.groupby(R2[f].values).transform("mean")
m2 = sm.OLS(Z.y, Z[xs]).fit(cov_type="cluster", cov_kwds={"groups": R2.event.values})
print("excl. 663:"); print(pd.DataFrame({"coef": m2.params, "se": m2.bse}).round(4))
pd.DataFrame({"coef": m.params, "se": m.bse, "coef_x663": m2.params, "se_x663": m2.bse}).to_csv(OUT / "c03_twfe.csv")
