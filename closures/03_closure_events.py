"""03: clean closure event list.
For each of the 35 stores that stop reporting: effective closure week (revenue collapses and stays down --
the raw last_date is NOT the closure date for ~10 stores, which trickle tiny sales for weeks and share
batch 'last dates'), liquidation (wind-down) onset, pre-closure revenue, verification evidence, overlaps,
neighbour counts by distance, usability.
rr = store revenue / mean revenue of same-state comp stores that week (removes season + 2026 decline).
Output: output/03_closure_events.csv, output/03_closed_rr_paths.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "analysis/data"; OUT = Path(__file__).resolve().parent / "output"
WEEKS = pd.date_range("2024-10-07", "2026-10-05", freq="W-MON")


def hav(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dp, dl = p2 - p1, np.radians(np.asarray(lng2) - lng1)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


def load():
    st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["first_week", "last_week", "first_date", "last_date"])
    w = pd.read_parquet(OUT / "01_store_week.parquet").merge(st[["store_id", "state"]], on="store_id")
    comp = st[st.comp_set != "non-comp"]
    ch = w[w.store_id.isin(comp.store_id)].groupby(["state", "week_start"]).revenue_usd.mean().rename("chain")
    w = w.join(ch, on=["state", "week_start"]); w["rr"] = w.revenue_usd / w.chain
    return st, w


if __name__ == "__main__":
    st, w = load()
    loc = pd.read_csv(OUT / "02_locator_check.csv").set_index("store_id").locator_live
    closed = st[st.closed_in_period].copy()
    rows, paths = [], []
    for c in closed.itertuples():
        x = w[w.store_id == c.store_id].set_index("week_start").rr.reindex(WEEKS)
        x = x[(x.index >= c.first_week + pd.Timedelta(weeks=1)) & (x.index <= c.last_week)]  # drop partial first wk
        obs = x.dropna()
        med = obs.iloc[:-1].median() if len(obs) > 2 else np.nan
        # effective closure week e: earliest week w with rr<0.3*med such that mean rr over [w, last] < 0.35*med
        e = None
        for t in obs.index:
            tail = obs[obs.index >= t]
            if obs[t] < 0.3 * med and tail.mean() < 0.35 * med:
                e = t; break
        censored_end = e is None
        if e is None:
            e = c.last_week + pd.Timedelta(weeks=1)
        rel = ((obs.index - e).days // 7)
        base = obs[(rel >= -40) & (rel <= -14)]
        B = base.median() if len(base) >= 4 else obs[rel < -8].median()
        # liquidation onset: earliest week in [-16,-1] from which the 3-wk rolling mean stays >= 1.2*B for the rest of the run
        pre = obs[(rel >= -16) & (rel < 0)]
        roll = pre.rolling(3, min_periods=2).mean()
        onset = None
        for t in pre.index:
            if (roll[roll.index >= t] >= 1.2 * B).mean() >= 0.8 and pre[t] >= 1.1 * B:
                onset = t; break
        onset_rel = None if onset is None else int((onset - e).days // 7)
        peak = obs[(rel >= -12) & (rel < 0)].max() / B if B else np.nan
        trickle_weeks = int(((c.last_week - e).days // 7) + 1) if not censored_end else 0
        # closed store's own revenue in clean pre window [-26,-13]
        raw = w[w.store_id == c.store_id].set_index("week_start")
        rel_raw = (raw.index - e).days // 7
        pre_win = raw[(rel_raw >= -26) & (rel_raw <= -13)]
        spike = peak >= 1.5
        live = bool(loc.get(c.store_id, np.nan))
        if live:
            status = "NOT a closure: still on ODP locator, no liquidation (feed drop 2025-12-01, same week as CA outage)"
        elif spike:
            status = "verified: liquidation spike + removed from ODP locator"
        else:
            status = "verified: removed from ODP locator (revenue collapse, weak/early spike)"
        rows.append(dict(store_id=c.store_id, city=c.city_clean, state=c.state, lat=c.lat, lng=c.lng,
                         raw_last_date=c.last_date.date(), close_week=e.date(), censored_end=censored_end,
                         trickle_weeks_after_close=trickle_weeks, liq_onset_rel=onset_rel, liq_peak_x_base=round(peak, 2),
                         base_rr=round(B, 3), pre_weeks_avail=int((obs.index < e).sum()), pre_rev_wk=pre_win.revenue_usd.mean(),
                         pre_rr=pre_win.rr.mean(), n_pre_win=len(pre_win),
                         post_weeks_avail=int((WEEKS >= e).sum()), locator_live=live, status=status))
        paths.append(pd.DataFrame({"store_id": c.store_id, "rel": rel, "rr_over_base": (obs / B).values}))
    ev = pd.DataFrame(rows)
    # news evidence found by web search (see report)
    news = {6478: "AOL/SLO Tribune 2025-01-28: Arroyo Grande OfficeMax (1130 W Branch St) closing, final sale",
            6760: "Jax Daily Record 2025-01-27: OfficeMax River City Marketplace (13275 City Square Dr, 32218) closing in ~2 months",
            945: "Fresno Bee via AOL: downtown Fresno Office Depot (Divisadero & Tulare) last day Feb 21 (zip 93721 matches)"}
    ev["news"] = ev.store_id.map(news).fillna("")
    # neighbours (all other stores not themselves closing in a +-30wk window) and overlap with other closures
    real = ev[~ev.locator_live]
    for i, r in ev.iterrows():
        d = hav(r.lat, r.lng, st.lat.values, st.lng.values)
        s2 = st.assign(dist=d)
        s2 = s2[(s2.state == r.state) & (s2.store_id != r.store_id) & ~s2.store_id.isin(real.store_id)]
        for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 40)]:
            ev.loc[i, f"n_{lo}_{hi}"] = int(((s2.dist >= lo) & (s2.dist < hi)).sum())
        ev.loc[i, "nearest_open_mi"] = round(s2.dist.min(), 1)
        o = real[(real.store_id != r.store_id) & (real.state == r.state)]
        od = hav(r.lat, r.lng, o.lat.values, o.lng.values)
        dt = (pd.to_datetime(o.close_week) - pd.Timestamp(r.close_week)).dt.days.values / 7
        ov = o[(od < 20) & (np.abs(dt) <= 30)]
        ev.loc[i, "overlap_closures_20mi_30wk"] = ",".join(map(str, ov.store_id)) if len(ov) else ""
    ce = pd.to_datetime(ev.close_week)
    ev["usable"] = (~ev.locator_live) & (ev.n_pre_win >= 6) & (ev.post_weeks_avail >= 8) & ((ev.n_0_5 + ev.n_5_10 + ev.n_10_20) >= 1)
    ev["why_not"] = np.select([ev.locator_live, ev.n_pre_win < 6, ev.post_weeks_avail < 8, (ev.n_0_5 + ev.n_5_10 + ev.n_10_20) < 1],
                              ["not a closure (feed drop)", "pre-period < 6 clean weeks (closed before/at data start)",
                               "post-period < 8 weeks (closed Sep 2026)", "no other store within 20 mi"], "")
    ev = ev.sort_values("close_week")
    ev.to_csv(OUT / "03_closure_events.csv", index=False)
    pd.concat(paths).to_csv(OUT / "03_closed_rr_paths.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(ev[["store_id", "city", "state", "raw_last_date", "close_week", "censored_end", "trickle_weeks_after_close", "liq_onset_rel",
              "liq_peak_x_base", "n_pre_win", "post_weeks_avail", "pre_rev_wk", "n_0_5", "n_5_10", "n_10_20", "nearest_open_mi",
              "overlap_closures_20mi_30wk", "usable", "why_not"]].to_string(index=False))
    print(ev.status.value_counts()); print("usable:", ev.usable.sum(), ev[ev.usable].state.value_counts().to_dict())
    print("liquidation onset (weeks before close):", ev.liq_onset_rel.describe().round(1).to_dict())
