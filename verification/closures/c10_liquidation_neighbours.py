"""c10: do neighbours LOSE sales while a nearby store runs its closing sale?
Per event x neighbour: lift = (neighbour / same-state far-control index) in a window, relative to the
clean pre window (wk -30..-15, before every store's liquidation onset), minus 1.
Windows: early liquidation -10..-5, late liquidation -4..-1, hangover 0..12, steady 13..26.
Units AND revenue. Aug-2026 duplicated weeks dropped. Inference: bootstrap over events.
Placebo: same calc for fake closures (open comp stores far from any closure) at real closure dates.
Output: output/c10_liq_neighbours.csv, printed table."""
import numpy as np, pandas as pd
from clib import *
rng = np.random.default_rng(3)
WIN = {"pre(-30..-15)": (-30, -15), "liq early(-10..-5)": (-10, -5), "liq late(-4..-1)": (-4, -1),
       "hangover(0..12)": (0, 12), "steady(13..26)": (13, 26)}
AUG = (WEEKS >= "2026-08-03") & (WEEKS <= "2026-08-31")


def lifts(W, st, real, foc, nb_max=20):
    e = pd.Timestamp(foc.close_week); rel = np.asarray((W.index - e).days // 7)
    d = pd.Series(hav(foc.lat, foc.lng, st.lat.values, st.lng.values), index=st.store_id.values)
    same = st.set_index("store_id").state.eq(foc.state)
    others = real[real.store_id != foc.store_id]
    near_other = pd.Series(False, index=st.store_id.values)
    for o in others[((others.close_week - e).dt.days / 7).between(-50, 42)].itertuples():
        near_other |= pd.Series(hav(o.lat, o.lng, st.lat.values, st.lng.values) < 20, index=st.store_id.values)
    ctrl = d.index[(d >= 40) & same & ~near_other]
    C = W.loc[:, ctrl]; C = C.loc[:, C[(rel >= -30) & (rel <= 26)].notna().mean() >= 0.8]
    if C.shape[1] < 5: return []
    Cb = C.mean(axis=1).values
    out = []
    for k in d.index[(d < nb_max) & same & (d.index != foc.store_id) & ~near_other]:
        r = W[k].values / Cb; r[AUG] = np.nan
        pre = r[(rel >= -30) & (rel <= -15)]
        if np.isfinite(pre).sum() < 6: continue
        b = np.nanmean(pre)
        row = dict(event=foc.store_id, store=k, dist=d[k])
        for n, (lo, hi) in WIN.items():
            x = r[(rel >= lo) & (rel <= hi)]
            row[n] = np.nanmean(x) / b - 1 if np.isfinite(x).sum() >= 2 else np.nan
        out.append(row)
    return out


res = {}
for value in ["units", "revenue_usd"]:
    st, ev, real, W = load(value)
    use = ev[ev.usable]
    rows = sum([lifts(W, st, real, r) for r in use.itertuples()], [])
    N = pd.DataFrame(rows)
    # placebo: open comp stores >=20 mi from any real closure, at real closure dates
    cand = st[(st.comp_set != "non-comp") & ~st.store_id.isin(ev.store_id)]
    far = np.ones(len(cand), bool)
    for o in real.itertuples(): far &= hav(o.lat, o.lng, cand.lat.values, cand.lng.values) >= 20
    cand = cand[far]; prow = []
    for i in range(150):
        r = use.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        p = cand[cand.state == r.state].sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        foc = pd.Series(dict(store_id=p.store_id, lat=p.lat, lng=p.lng, state=p.state, close_week=r.close_week))
        prow += [dict(x, event=f"fake{i}") for x in lifts(W, st, real, foc)]
    Pn = pd.DataFrame(prow)
    tab = []
    for n in list(WIN)[1:]:
        em = N.groupby("event")[n].mean().dropna()
        bs = [em.sample(len(em), replace=True, random_state=j).mean() for j in range(2000)]
        pm = Pn.groupby("event")[n].mean().dropna()
        pbs = [pm.sample(len(em), replace=True, random_state=j).mean() for j in range(2000)]
        tab.append(dict(value=value, window=n, events=len(em), neighbours=N[n].notna().sum(), mean_lift=em.mean(),
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), share_events_negative=(em < 0).mean(),
                        placebo_mean=pm.mean(), placebo_lo=np.percentile(pbs, 2.5), placebo_hi=np.percentile(pbs, 97.5)))
    res[value] = (pd.DataFrame(tab), N)
T = pd.concat([v[0] for v in res.values()]); T.to_csv(OUT / "c10_liq_neighbours.csv", index=False)
pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
N = res["units"][1]
print("\nper-event mean lift (units), within 20 mi:"); print(N.groupby("event")[list(WIN)[1:]].mean().round(3).to_string())
