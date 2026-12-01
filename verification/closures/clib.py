"""Shared helpers for the closure-recapture scripts (c03-c06)."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis/data"; OUT = Path(__file__).resolve().parent / "output"
WEEKS = pd.date_range("2024-10-07", "2026-10-05", freq="W-MON")
BANDS = [(0, 5), (5, 10), (10, 20), (20, 40)]
BLAB = ["0-5", "5-10", "10-20", "20-40"]


def hav(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dp, dl = p2 - p1, np.radians(np.asarray(lng2) - lng1)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


def load(value="revenue_usd", grp=None):
    """Returns stores, events, W (weeks x stores revenue, NaN = unusable week)."""
    st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["first_week", "last_week"])
    ev = pd.read_csv(OUT / "c02_events.csv", parse_dates=["close_week"])
    if grp is None:
        w = pd.read_parquet(OUT / "c00_store_week.parquet")
    else:
        w = pd.read_parquet(OUT / "c00_store_week_grp.parquet")
        w = w[w.grp.isin(grp)].groupby(["store_id", "week_start"])[[value]].sum().reset_index()
    W = w.pivot(index="week_start", columns="store_id", values=value).reindex(WEEKS)
    W = W.reindex(columns=st.store_id.values)
    # ramp: first 4 weeks of each store unusable
    for s in st.itertuples():   # feed-expansion / data-start cohorts are not openings: drop partial 1st week only
        ramp = 4 if s.entry_type == "later entry" else 1
        W.loc[W.index < s.first_week + pd.Timedelta(weeks=ramp), s.store_id] = np.nan
    # real closures: unusable from 16 weeks before effective closure (liquidation) onward
    real = ev[~ev.locator_live]
    for r in real.itertuples():
        W.loc[W.index >= r.close_week - pd.Timedelta(weeks=16), r.store_id] = np.nan
    # feed-drop stores: unusable after last data
    for r in ev[ev.locator_live].itertuples():
        W.loc[W.index >= r.close_week - pd.Timedelta(weeks=1), r.store_id] = np.nan
    return st, ev, real, W


def closed_series(ev_row, value="revenue_usd", grp=None):
    if grp is None:
        w = pd.read_parquet(OUT / "c00_store_week.parquet")
    else:
        w = pd.read_parquet(OUT / "c00_store_week_grp.parquet"); w = w[w.grp.isin(grp)]
        w = w.groupby(["store_id", "week_start"])[[value]].sum().reset_index()
    return w[w.store_id == ev_row.store_id].set_index("week_start")[value].reindex(WEEKS)


def event_calc(W, st, real, foc, cser, pre=(-26, -13), post=(0, 25), ctrl_min=40, ctrl_max=1e4, contam=True, twins=0,
               max_band=40, exclude_overlap_weeks=12):
    """Ratio DiD for one (real or fake) closure `foc` (needs store_id, lat, lng, state, close_week).
    cser: weekly revenue of the closing store (Series on WEEKS).
    Returns (event summary dict, neighbour rows list, path DataFrame) or None."""
    e = pd.Timestamp(foc.close_week)
    rel = np.asarray((W.index - e).days // 7)
    in_pre = (rel >= pre[0]) & (rel <= pre[1]); in_post = (rel >= post[0]) & (rel <= post[1])
    win = (rel >= min(pre[0], -40)) & (rel <= post[1])
    d = pd.Series(hav(foc.lat, foc.lng, st.lat.values, st.lng.values), index=st.store_id.values)
    same = st.set_index("store_id").state.eq(foc.state)
    others = real[real.store_id != foc.store_id]
    # controls: same state, >= ctrl_min mi, not within 20 mi of another closure active in [-40, +post]
    oc = others[((others.close_week - e).dt.days / 7).between(-40 - 8, post[1] + 16)]
    near_other = pd.Series(False, index=st.store_id.values)
    for o in oc.itertuples():
        near_other |= pd.Series(hav(o.lat, o.lng, st.lat.values, st.lng.values) < 20, index=st.store_id.values)
    ctrl_ids = d.index[(d >= ctrl_min) & (d < ctrl_max) & same & ~near_other & (d.index != foc.store_id)]
    C = W.loc[:, ctrl_ids]
    # analysis weeks = window weeks where most same-state stores report (data start / CA outage)
    cover = W.loc[:, same[same].index].notna().mean(axis=1).values >= 0.5
    in_pre &= cover; in_post &= cover
    C = C.loc[:, C[in_pre | in_post].notna().mean() >= 0.9]
    if C.shape[1] < 5:
        return None
    Cbar = C.mean(axis=1)
    cs = cser.values
    rel_c = np.nanmean(cs[in_pre] / Cbar.values[in_pre])
    if not np.isfinite(rel_c) or (~np.isnan(cs[in_pre])).sum() < 5:
        return None
    post_ok = in_post & Cbar.notna().values
    cf = rel_c * Cbar.values[post_ok].mean()                       # counterfactual closed-store weekly revenue
    nb_ids = d.index[(d < max_band) & same & (d.index != foc.store_id)]
    rows, paths = [], []
    for k in nb_ids:
        y = W[k].values.astype(float).copy()
        if contam:  # drop weeks affected by other closures within 20 mi of this neighbour
            for o in others.itertuples():
                if hav(o.lat, o.lng, st.lat[st.store_id == k].values[0], st.lng[st.store_id == k].values[0]) < 20:
                    relo = np.asarray((W.index - o.close_week).days // 7)
                    if o.close_week > e:
                        y[relo >= -exclude_overlap_weeks] = np.nan
                    else:
                        y[relo < 8] = np.nan
        ok_pre = in_pre & ~np.isnan(y); ok_post = post_ok & ~np.isnan(y)
        if ok_pre.sum() < 5 or ok_post.sum() < 6:
            continue
        if twins:
            # twin controls: controls whose pre-window log-revenue shape best matches the neighbour's
            ly = np.log(y[in_pre]); Lc = np.log(C.values[in_pre])
            good = ~np.isnan(ly)
            dev = (Lc[good] - Lc[good].mean(0)) - (ly[good] - ly[good].mean())[:, None]
            rm = np.sqrt(np.nanmean(dev ** 2, axis=0))
            tw = C.iloc[:, np.argsort(rm)[:twins]].mean(axis=1).values
            base = tw
        else:
            base = Cbar.values
        relk = np.nanmean(y[ok_pre] / base[ok_pre])
        inc = np.nanmean(y[ok_post] - relk * base[ok_post])
        b = BLAB[[i for i, (lo, hi) in enumerate(BANDS) if lo <= d[k] < hi][0]]
        rows.append(dict(event=foc.store_id, store_id=k, dist=d[k], band=b, pre_rev=relk * np.nanmean(base[ok_pre]),
                         rel_pre=relk, inc_wk=inc, share=inc / cf, lift=inc / (relk * base[ok_post].mean()),
                         n_pre=int(ok_pre.sum()), n_post=int(ok_post.sum())))
        pth = (y - relk * base) / (rel_c * Cbar.values)
        paths.append(pd.DataFrame({"event": foc.store_id, "store_id": k, "band": b, "rel": rel[win], "contrib": pth[win]}))
    summ = dict(event=foc.store_id, close_week=e, state=foc.state, rel_c=rel_c, cf_wk=cf, n_ctrl=C.shape[1],
                closed_pre_rev=np.nanmean(cs[in_pre]))
    for b in BLAB:
        rb = [r for r in rows if r["band"] == b]
        summ[f"n_{b}"] = len(rb); summ[f"R_{b}"] = sum(r["inc_wk"] for r in rb) / cf
    return summ, rows, (pd.concat(paths) if paths else pd.DataFrame())
