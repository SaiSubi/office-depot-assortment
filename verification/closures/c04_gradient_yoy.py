"""c04: two designs that remove the metro / seasonality noise that dominates c03.
(A) Within-event distance gradient (event FE): neighbour lift_ke = a_e + beta * x_ke, x_ke = Huff share_k * CF_e / pre_rev_k,
    Huff share = exp(-d/lambda) normalised over all same-state stores <40 mi of the closure. a_e absorbs any metro-wide
    shock in that event's 40-mi area, so beta = recapture that decays with distance (lower bound if some recapture is uniform).
(B) Seasonally matched (YoY) DiD: neighbour post-week revenue vs the SAME calendar week a year earlier, scaled by the
    same-state far-control YoY growth; closed store's counterfactual = its own revenue in that week a year earlier x control
    YoY growth. Only post weeks whose t-52 is observed and before the liquidation.
Output: output/c04_gradient.csv, output/c04_yoy_events.csv
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from clib import *
rng = np.random.default_rng(11)
st, ev, real, W = load()
S = pd.read_csv(OUT / "c03_event_recapture.csv"); N = pd.read_csv(OUT / "c03_neighbour_effects.csv")
S = S[S.event != 129]; N = N[N.event.isin(S.event)].merge(S[["event", "cf_wk"]], on="event")
out = []
for lam in [2, 3, 5, 8, 12]:
    N["h"] = np.exp(-N.dist / lam); N["hs"] = N.h / N.groupby("event").h.transform("sum")
    N["x"] = N.hs * N.cf_wk / N.pre_rev
    for fe, sub in [("event FE", N), ("event FE excl.663", N[N.event != 663]), ("no FE", N), ("no FE excl.663", N[N.event != 663])]:
        f = "lift ~ x + C(event)" if "FE" in fe and "no" not in fe else "lift ~ x"
        m = smf.ols(f, sub).fit(cov_type="cluster", cov_kwds={"groups": sub.event})
        # event bootstrap
        evs = sub.event.unique(); bs = []
        for _ in range(500):
            pick = rng.choice(evs, len(evs)); bb = pd.concat([sub[sub.event == e].assign(event=f"{e}_{i}") for i, e in enumerate(pick)])
            bs.append(smf.ols(f, bb).fit().params["x"])
        out.append(dict(lam=lam, spec=fe, beta=m.params["x"], se=m.bse["x"], boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
                        n_pairs=len(sub), n_events=sub.event.nunique()))
        print(out[-1])
G = pd.DataFrame(out); G.to_csv(OUT / "c04_gradient.csv", index=False)

# (B) YoY-matched
use = ev[ev.store_id.isin(S.event) | ev.store_id.isin([6745, 6750])]
rows = []
wk = pd.Series(np.arange(len(WEEKS)), index=WEEKS)
for r in ev[~ev.locator_live & ev.usable | ev.store_id.isin([6567, 948, 2162])].itertuples():
    e = r.close_week
    cser = closed_series(r)
    d = pd.Series(hav(r.lat, r.lng, st.lat.values, st.lng.values), index=st.store_id.values)
    same = st.set_index("store_id").state.eq(r.state)
    others = real[real.store_id != r.store_id]
    near_other = pd.Series(False, index=st.store_id.values)
    for o in others.itertuples():
        near_other |= pd.Series(hav(o.lat, o.lng, st.lat.values, st.lng.values) < 20, index=st.store_id.values)
    C = W.loc[:, d.index[(d >= 40) & same & ~near_other]]
    post = [t for t in WEEKS if 0 <= (t - e).days // 7 <= 25 and (t - pd.Timedelta(weeks=52)) in wk.index
            and (t - pd.Timedelta(weeks=52)) < e - pd.Timedelta(weeks=16)]
    if not post: continue
    lag = [t - pd.Timedelta(weeks=52) for t in post]
    Cg = (C.loc[post].values / C.loc[lag].values)          # control store YoY ratios
    g = np.nanmean(Cg, axis=1)                              # mean control YoY growth per week
    cf = cser.loc[lag].values * g
    okc = ~np.isnan(cf)
    if okc.sum() < 4: continue
    for k in d.index[(d < 40) & same & (d.index != r.store_id)]:
        y1, y0 = W.loc[post, k].values, W.loc[lag, k].values
        if contam_bad := any((hav(o.lat, o.lng, st.lat[st.store_id == k].values[0], st.lng[st.store_id == k].values[0]) < 20)
                             and (o.close_week - pd.Timedelta(weeks=16) <= post[-1]) and (o.close_week + pd.Timedelta(weeks=8) >= lag[0])
                             for o in others.itertuples()):
            continue
        ok = okc & ~np.isnan(y1) & ~np.isnan(y0)
        if ok.sum() < 4: continue
        inc = np.mean(y1[ok] - y0[ok] * g[ok])
        b = BLAB[[i for i, (lo, hi) in enumerate(BANDS) if lo <= d[k] < hi][0]]
        rows.append(dict(event=r.store_id, store_id=k, dist=d[k], band=b, inc_wk=inc, cf_wk=np.mean(cf[ok]),
                         lift=inc / np.mean(y0[ok] * g[ok]), n_weeks=int(ok.sum())))
Y = pd.DataFrame(rows); Y.to_csv(OUT / "c04_yoy_neighbours.csv", index=False)
E = Y.groupby(["event", "band"]).inc_wk.sum().unstack().fillna(0).join(Y.groupby("event").cf_wk.first())
for b in BLAB:
    if b not in E: E[b] = 0.0
E["n_weeks"] = Y.groupby("event").n_weeks.max()
E.to_csv(OUT / "c04_yoy_events.csv")
print(E.round(0))
def agg(E_, bands): return E_[list(bands)].sum(1).sum() / E_.cf_wk.sum()
for bands in [("0-5", "5-10"), ("0-5", "5-10", "10-20"), ("20-40",)]:
    has = E[(Y.groupby("event").band.apply(lambda s: s.isin(bands).any()))]
    bs = [agg(has.sample(len(has), replace=True, random_state=i), bands) for i in range(2000)]
    print(f"YoY-matched {'+'.join(bands)}: R={agg(has, bands):+.3f} 95%CI [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] events={len(has)}")
print("YoY per-neighbour lift by band:", Y.groupby("band").lift.agg(["mean", "count"]).round(3).to_dict())
