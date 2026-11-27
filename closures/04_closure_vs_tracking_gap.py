"""04: are the 35 "stops" real closures or tracking gaps?

Contrast group with KNOWN tracking gaps: the 9 CA stores that all vanish from the feed in the same week
(last week 2025-12-01). 7 return on 2026-04-20 (so they were open), 2 never return but are still live on the
ODP store locator (2210 Chula Vista, 2256 Rohnert Park). Placebo group: every comp store at a fake stop date.

Signals measured in the weeks before the last full week of sales (rel = weeks to stop, stop = rel 0):
  spike      max 3-wk mean revenue in rel -12..-1 / baseline (rel -40..-14), both vs same-state comp mean (rr)
  markdown   store price index (revenue / units*national median price) in rel -6..-1, minus baseline
  breadth    distinct products sold in last 2 wks / distinct products in peak 3 wks (shelves emptying)
  furniture  furniture share of revenue in rel -8..-1 minus baseline (fixtures/display sell-off)
  taper      revenue in final week vs the 3 weeks before (abrupt cut ~1, wind-down <1)
  batch      number of other stores whose feed stops the same week
Output: output/04_signals.csv, output/04_summary.txt, output/04_closure_vs_gap_paths.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent / "output"
w = pd.read_parquet(OUT / "01_store_week.parquet")
g = pd.read_parquet(OUT / "01_store_week_grp.parquet")
st = pd.read_csv(ROOT / "analysis/data/full_clean/stores_clean.csv")
ev = pd.read_csv(OUT / "03_closure_events.csv", parse_dates=["close_week"])
W = pd.DatetimeIndex(sorted(w.week_start.unique()))

w = w.merge(st[["store_id", "state", "comp_set"]], on="store_id")
comp_ids = set(st.loc[st.comp_set != "non-comp", "store_id"])
chain = w[w.store_id.isin(comp_ids)].groupby(["state", "week_start"]).revenue_usd.mean().rename("chain")
w = w.join(chain, on=["state", "week_start"]); w["rr"] = w.revenue_usd / w.chain
fur = g[g.grp == "furniture"].groupby(["store_id", "week_start"]).revenue_usd.sum().rename("fur")
w = w.join(fur, on=["store_id", "week_start"]); w["fur_sh"] = w.fur.fillna(0) / w.revenue_usd
W_by = {s: d.set_index("week_start").sort_index() for s, d in w.groupby("store_id")}
last_wk = w.groupby("store_id").week_start.max()
n_stop_same_wk = last_wk[last_wk < W[-1]].value_counts()


def signals(sid, stop):
    """stop = last week counted as a 'normal-feed' week before the store disappears/collapses."""
    d = W_by[sid]; d = d[d.index <= stop]
    rel = (d.index - stop).days // 7
    base = d[(rel >= -40) & (rel <= -14)]
    if len(base) < 4:
        base = d[rel <= -9]
    if len(base) < 3:
        return None
    B = base.rr.median()
    pre = d[(rel >= -12) & (rel <= -1)]
    spike = pre.rr.rolling(3, min_periods=2).mean().max() / B
    mk = d[(rel >= -6) & (rel <= -1)].price_idx.mean() - base.price_idx.median()
    roll = d.n_products.rolling(3).mean()
    peak_np = roll[(rel >= -12) & (rel <= 0)].max()
    breadth = d[rel >= -1].n_products.mean() / peak_np
    furn = d[(rel >= -8) & (rel <= -1)].fur_sh.mean() - base.fur_sh.median()
    taper = d[rel == 0].revenue_usd.sum() / d[(rel >= -3) & (rel <= -1)].revenue_usd.mean()
    return dict(spike=spike, markdown_pct=100 * mk, breadth=breadth, furniture_pp=100 * furn, taper=taper,
                batch=int(n_stop_same_wk.get(last_wk[sid], 1) - 1) if last_wk[sid] < W[-1] else 0)


rows = []
# 1) suspected closures: stop = week before effective closure (c02 close_week); feed-drop pair handled below
for r in ev.itertuples():
    if r.locator_live:
        continue
    s = signals(r.store_id, r.close_week - pd.Timedelta(weeks=1))
    if s:
        rows.append(dict(store_id=r.store_id, group="closure (off locator)", collapse_week=r.close_week.date(), **s))
# 2) known tracking gaps: the 9 CA stores whose feed stops after 2025-12-01
drop_wk = pd.Timestamp("2025-12-01")
gap_ids = sorted(set(w[w.week_start == drop_wk].store_id) - set(w[w.week_start == drop_wk + pd.Timedelta(weeks=1)].store_id))
for sid in gap_ids:
    s = signals(sid, drop_wk - pd.Timedelta(weeks=1))  # last FULL week, as for closures
    back = (w[(w.store_id == sid) & (w.week_start > drop_wk)].week_start.min())
    lab = "tracking gap (returned)" if pd.notna(back) else "tracking gap (never returned, still on locator)"
    rows.append(dict(store_id=sid, group=lab, collapse_week=drop_wk.date(), **s))
# 3) placebo: comp stores at fake stop dates spread over the window
rng = np.random.default_rng(7)
cands = W[(W >= pd.Timestamp("2025-06-01")) & (W <= pd.Timestamp("2026-07-01"))]
cands = cands[(cands < pd.Timestamp("2026-08-03")) | (cands > pd.Timestamp("2026-08-31"))]
for sid in sorted(comp_ids):
    for t in rng.choice(cands, 2, replace=False):
        s = signals(sid, pd.Timestamp(t))
        if s:
            rows.append(dict(store_id=sid, group="placebo (open comp store)", collapse_week=(pd.Timestamp(t) + pd.Timedelta(weeks=1)).date(), **s))
sig = pd.DataFrame(rows)
sig["batch"] = np.where(sig.group.str.startswith("placebo"), np.nan, sig.batch)
sig.to_csv(OUT / "04_signals.csv", index=False)

cols = ["spike", "markdown_pct", "breadth", "furniture_pp", "taper", "batch"]
summ = sig.groupby("group")[cols].median().round(2)
summ["n"] = sig.groupby("group").size()
pl = sig[sig.group.str.startswith("placebo")]
thr = dict(spike=pl.spike.quantile(0.99), breadth=pl.breadth.quantile(0.01), fur=pl.furniture_pp.quantile(0.99))
cl = sig[sig.group.str.startswith("closure")]
lines = [f"median signals by group\n{summ.to_string()}",
         f"\nplacebo 99th pct spike = {thr['spike']:.2f}; 1st pct breadth = {thr['breadth']:.2f}",
         f"closures with spike above placebo p99: {(cl.spike > thr['spike']).sum()} of {len(cl)}",
         f"closures with breadth below placebo p1: {(cl.breadth < thr['breadth']).sum()} of {len(cl)}",
         f"placebo 99th pct furniture share change = {thr['fur']:.2f} pp",
         f"closures with furniture sell-off above placebo p99: {(cl.furniture_pp > thr['fur']).sum()} of {len(cl)}",
         f"RULE (spike>p99 OR furniture>p99): closures {((cl.spike > thr['spike']) | (cl.furniture_pp > thr['fur'])).sum()} of {len(cl)}; "
         f"tracking gaps {((sig.group.str.startswith('tracking')) & ((sig.spike > thr['spike']) | (sig.furniture_pp > thr['fur']))).sum()} of {sig.group.str.startswith('tracking').sum()}; "
         f"placebo {((pl.spike > thr['spike']) | (pl.furniture_pp > thr['fur'])).mean():.1%}",
         f"\nclosures failing the rule (weak evidence):\n{cl[(cl.spike <= thr['spike']) & (cl.furniture_pp <= thr['fur'])].round(2).to_string(index=False)}",
         f"\nper-store detail\n{sig[~sig.group.str.startswith('placebo')].sort_values(['group', 'collapse_week']).round(2).to_string(index=False)}"]
txt = "\n".join(lines); print(txt); (OUT / "04_summary.txt").write_text(txt)

# chart: event paths rr/base for closures vs tracking gaps
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for k, (lab, ids, stops) in enumerate([
        ("Stores that closed (gone from ODP locator)", cl.store_id, pd.to_datetime(cl.collapse_week)),
        ("Known tracking gaps (9 CA stores, Dec 2025)", pd.Series(gap_ids), pd.Series([drop_wk] * len(gap_ids)))]):
    P = []
    for sid, stop in zip(ids, stops):
        d = W_by[sid]; d = d[(d.index <= stop + pd.Timedelta(weeks=6))]
        rel = (d.index - stop).days // 7
        B = d[(rel >= -40) & (rel <= -14)].rr.median()
        s = pd.Series((d.rr / B).values, index=rel).reindex(range(-20, 7))
        s[s.index > 0] = s[s.index > 0].fillna(0)
        ax[k].plot(s.index, s.values, color="0.75", lw=0.8); P.append(s)
    ax[k].plot(range(-20, 7), pd.concat(P, axis=1).median(axis=1), color="C3" if k == 0 else "C0", lw=2.5, label="median")
    ax[k].axvline(-0.5, color="k", ls=":", lw=1); ax[k].axhline(1, color="k", lw=0.5)
    ax[k].set_title(lab, fontsize=10); ax[k].set_xlabel("weeks relative to the week sales collapse (0)"); ax[k].legend()
ax[0].set_ylabel("store revenue / its own baseline\n(both vs same-state comp stores)"); ax[0].set_ylim(0, 8)
fig.tight_layout(); fig.savefig(OUT / "04_closure_vs_gap_paths.png", dpi=150)
