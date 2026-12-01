"""c12: closure recapture as ONE pooled panel regression over all closures (handles chained/overlapping closures).

Why: c11 (one comparison per closure) leaves only ~5 closures with a clean 26-week after period, because
closures in the same metro come ~20 weeks apart (Houston 663->17->61, Orlando 511->6659->2148, Palm Beach
2280->211, DFW 2518->554/406). Here every closure's effect is estimated jointly and overlapping effects add up.

Model (store s, week t; revenue scaled by the store's own baseline level):
    y_st / base_s = a_s + g_{G(s),t} + sum_b R_b * X_b,st + e
    X_b,st = sum over closures o with s in catchment(o) of dose_{s,o} * 1[weeks since o's collapse in bin b]
    dose_{s,o} = closed store's pre-closure weekly sales / sum of pre-closure weekly sales of o's catchment
  => R_b = share of the closed store's sales that shows up in its catchment in bin b (recapture), assuming the
     recaptured sales spread across catchment stores in proportion to their size.
  Catchment(o) = 5 nearest same-state stores within 20 mi (stores closing within +-26 wks of o excluded).
  Buffer = 6th-8th nearest within 20 mi: their weeks -10..+52 around o are dropped (neither treated nor control).
  Comparison G: "state" (week effects per state = far comparison) or "metro" (week effects per metro, 40 mi
  around 11 metro centres, rest of state pooled = same-metro comparison that absorbs metro swings).
  Bins (weeks since collapse): pre -30..-21, pre -20..-11 (should be ~0), liquidation -10..-1, hangover 0..12,
  steady 13..26, long run 27+ (all post weeks binned so store levels come from pre-closure weeks only).
  Data: 2025-02-03 .. 2026-10-05, Aug-2026 duplicated weeks dropped, closed stores dropped from 16 wks pre-close.
Inference: randomization placebo (each real closure re-assigned to a random open comp store in the same metro,
  >= 10 mi away, same date; fake terms estimated alongside the real ones, 200 draws). Fake catchments show a
  systematic positive drift (~+0.06..0.10 by steady state, also far from any closure, at random dates, with closed
  stores removed, and with an exact solver) -> catchment-type stores (clustered near other stores) drift up vs
  isolated stores. HEADLINE = placebo-adjusted: R - mean(placebo), uncertainty = placebo sd.
Outputs: output/c12_*.csv, output/c12_*.png
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from clib import hav, WEEKS, OUT, D

rng = np.random.default_rng(12)
T = len(WEEKS); START = WEEKS.get_loc(pd.Timestamp("2025-02-03"))
AUG = np.asarray((WEEKS >= "2026-08-03") & (WEEKS <= "2026-08-31"))
st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["first_week", "last_week"])
ev = pd.read_csv(OUT / "c02_events.csv", parse_dates=["close_week"])
real = ev[~ev.locator_live].reset_index(drop=True)
SID = st.store_id.values; NS = len(SID); LAT, LNG, STATE = st.lat.values, st.lng.values, st.state.values
COL = {s: i for i, s in enumerate(SID)}
DIST = np.vstack([hav(LAT[i], LNG[i], LAT, LNG) for i in range(NS)])
COMP = (st.comp_set != "non-comp").values
R_IDX = np.array([WEEKS.get_loc(t) for t in real.close_week]); R_COL = np.array([COL[s] for s in real.store_id])
ONSET = np.array([int(x) if pd.notna(x) else -10 for x in real.liq_onset_rel])
IS_CLOSED = np.isin(SID, real.store_id)
CENTRES = {'Houston': (29.76, -95.37, 'TX'), 'Dallas-FW': (32.85, -97.0, 'TX'), 'San Antonio': (29.42, -98.49, 'TX'),
           'Austin': (30.27, -97.74, 'TX'), 'South FL': (26.1, -80.2, 'FL'), 'Orlando': (28.54, -81.38, 'FL'),
           'Tampa Bay': (27.95, -82.6, 'FL'), 'Jacksonville': (30.33, -81.66, 'FL'), 'LA': (34.0, -118.1, 'CA'),
           'SF Bay': (37.6, -122.1, 'CA'), 'San Diego': (32.8, -117.1, 'CA')}
METRO = np.array([f"rest_{s}" for s in STATE], dtype=object)
for m, (la, lo, s) in CENTRES.items():
    METRO[(hav(la, lo, LAT, LNG) < 40) & (STATE == s)] = m
# reference period = each catchment store's weeks up to 11 weeks before the closure (before liquidation)
BINS = {"liquidation -10..-1": (-10, -1), "hangover 0..12": (0, 12), "steady 13..26": (13, 26), "long run 27+": (27, 999)}
# pre-trend test: reference = weeks <= -21, so the -20..-11 bin should be ~0
PRETEST = {"pre -20..-11": (-20, -11)} | BINS
FINE = {"-10..-6": (-10, -6), "-5..-1": (-5, -1)} | {f"{a}..{a + 3}": (a, a + 3) for a in range(0, 40, 4)} | {"40+": (40, 999)}


def panel(value):
    w = pd.read_parquet(OUT / "c00_store_week.parquet")
    M = w.pivot(index="week_start", columns="store_id", values=value).reindex(index=WEEKS, columns=SID)
    for s in st.itertuples():
        ramp = 4 if s.entry_type == "later entry" else 1
        M.loc[M.index < s.first_week + pd.Timedelta(weeks=ramp), s.store_id] = np.nan
    M = M.values.astype(float)
    raw = M.copy()                                  # closed stores' own sales (for dose)
    M[AUG] = np.nan; M[:START] = np.nan
    for oi in range(len(R_COL)):
        M[max(R_IDX[oi] - 16, 0):, R_COL[oi]] = np.nan
    return M, raw


def catchments(centre_cols, close_idx, K, maxd=20.0, exclude_closing=True):
    """for each (centre store, date): catchment (K nearest within maxd) and buffer (ranks K+1..8 within 20 mi)."""
    out = []
    for c, ci in zip(centre_cols, close_idx):
        d = DIST[c]; ok = (STATE == STATE[c]) & (np.arange(NS) != c)
        if exclude_closing:
            for oj in range(len(R_COL)):
                if abs(R_IDX[oj] - ci) <= 26:
                    ok[R_COL[oj]] = False
        idx = np.where(ok)[0]; idx = idx[np.argsort(d[idx])]
        catch = idx[(d[idx] < maxd)][:K]
        buf = idx[(d[idx] < 20)][K:8] if K < 8 else idx[:0]
        out.append((catch, buf))
    return out


def level(raw, col, ci, onset):
    """pre-closure weekly level of a store: weeks [-30, onset-1] relative to ci, Aug-2026 excluded."""
    a, b = max(ci - 30, 0), ci + onset - 1
    x = raw[a:b + 1, col]; x = x[np.isfinite(x) & ~AUG[a:b + 1]]
    return x.mean() if len(x) >= 4 else np.nan


def design(M, raw, centres, close_idx, onsets, CH, bins, closed_levels=None):
    """regressors X (T x NS x nbins) and mask of dropped buffer cells."""
    X = np.zeros((T, NS, len(bins))); drop = np.zeros((T, NS), bool)
    wk = np.arange(T); used = 0
    for k, (c, ci, on) in enumerate(zip(centres, close_idx, onsets)):
        catch, buf = CH[k]
        if len(catch) == 0:
            continue
        L0 = closed_levels[k] if closed_levels is not None else level(raw, c, ci, on)
        if not np.isfinite(L0):   # closed before the data had a clean pre period: typical closed store = 0.74 x state mean
            ref = slice(START, START + 8)
            L0 = 0.74 * np.nanmean(raw[ref][:, (STATE == STATE[c]) & COMP])
        Lk = np.array([level(raw, j, ci, on) for j in catch])
        for i, j in enumerate(catch):
            if not np.isfinite(Lk[i]):
                x = M[np.isfinite(M[:, j]), j][:8]; Lk[i] = x.mean() if len(x) else np.nan
        if not np.isfinite(Lk).all() or Lk.sum() <= 0:
            continue
        dose = L0 / Lk.sum(); rel = wk - ci; used += 1
        for bi, (a, b) in enumerate(bins.values()):
            m = (rel >= a) & (rel <= b)
            X[np.ix_(m, catch, [bi])] += dose
        drop[np.ix_((rel >= -10) & (rel <= 52), buf)] = True
    return X, drop, used


def fe_ols(M, Xs, groups, drop, weights=None):
    """y/base = a_s + g_{G,t} + X b. Returns coefficient vector for the stacked regressors in Xs (list of arrays)."""
    X = np.concatenate(Xs, axis=2)
    Y = M.copy(); Y[drop] = np.nan
    treated_any = (X != 0).any(2)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore", RuntimeWarning)
        base = np.array([np.nanmean(np.where(treated_any[:, s], np.nan, Y[:, s])) for s in range(NS)])
        base2 = np.nanmean(Y, 0); base = np.where(np.isfinite(base) & ((~treated_any & np.isfinite(Y)).sum(0) >= 6), base, base2)
    ok = np.isfinite(Y) & np.isfinite(base)[None, :]
    tt, ss = np.where(ok)
    y = Y[tt, ss] / base[ss]; Z = X[tt, ss, :]
    gid = pd.factorize(pd.Series(groups[ss]).astype(str) + "_" + tt.astype(str))[0]
    sid = pd.factorize(ss)[0]
    A = np.column_stack([y, Z])
    cnt = {k: np.bincount(g).astype(float) for k, g in (("s", sid), ("g", gid))}
    for _ in range(80):
        for k, g in (("s", sid), ("g", gid)):
            sums = np.vstack([np.bincount(g, A[:, j], minlength=len(cnt[k])) for j in range(A.shape[1])]).T
            A -= (sums / cnt[k][:, None])[g]
    keep = np.abs(A[:, 1:]).sum(0) > 1e-9
    b = np.full(Z.shape[1], np.nan)
    b[keep] = np.linalg.lstsq(A[:, 1:][:, keep], A[:, 0], rcond=None)[0]
    return b


def fit(M, raw, K=5, bins=BINS, G="metro", excl=(), maxd=20.0, n_placebo=0):
    keep = [i for i in range(len(R_COL)) if real.store_id[i] not in excl]
    cent, ci, on = R_COL[keep], R_IDX[keep], ONSET[keep]
    CH = catchments(cent, ci, K, maxd)
    X, drop, used = design(M, raw, cent, ci, on, CH, bins)
    Mx = M.copy()
    for i in range(len(R_COL)):            # excluded closures: drop their catchment weeks -30..+52
        if i not in keep:
            (c0, b0), = catchments([R_COL[i]], [R_IDX[i]], K, maxd)
            rel = np.arange(T) - R_IDX[i]; Mx[np.ix_((rel >= -30) & (rel <= 52), np.r_[c0, b0].astype(int))] = np.nan
    groups = METRO if G == "metro" else STATE
    b = fe_ols(Mx, [X], groups, drop)
    res = pd.Series(b, index=list(bins)); plc = []
    if n_placebo:
        for r in range(n_placebo):   # location-matched: random open comp store in the same metro, >= 10 mi away
            fc = np.array([rng.choice(np.where(COMP & ~IS_CLOSED & (METRO == METRO[c]) & (DIST[c] >= 10))[0]) for c in cent])
            FCH = catchments(fc, ci, K, maxd, exclude_closing=True)
            FL = np.array([level(raw, c, i_, o_) for c, i_, o_ in zip(fc, ci, on)])
            FX, fdrop, _ = design(M, raw, fc, ci, on, FCH, bins, closed_levels=FL)
            bb = fe_ols(Mx, [X, FX], groups, drop | fdrop)
            plc.append(bb[len(bins):])
        plc = pd.DataFrame(plc, columns=list(bins))
    return res, plc, used


def summarise(res, plc):
    out = pd.DataFrame({"R": res})
    if len(plc):
        out["placebo_sd"] = plc.std(); out["lo"] = res - 1.96 * plc.std(); out["hi"] = res + 1.96 * plc.std()
        out["p_two_sided"] = [(np.abs(plc[c] - plc[c].mean()) >= abs(res[c] - plc[c].mean())).mean() for c in res.index]
        out["placebo_mean"] = plc.mean()
        out["R_adj"] = res - plc.mean(); out["adj_lo"] = out.R_adj - 1.96 * plc.std(); out["adj_hi"] = out.R_adj + 1.96 * plc.std()
    return out


if __name__ == "__main__":
    M, raw = panel("revenue_usd")
    pd.set_option("display.width", 220)
    allres = []
    for G in ["metro", "state"]:
        res, plc, used = fit(M, raw, G=G, n_placebo=200)
        s = summarise(res, plc); s["comparison"] = G; allres.append(s)
        print(f"\n=== comparison: {G} week effects | closures used {used} ===\n{s.round(3).to_string()}")
        rp, pp, _ = fit(M, raw, G=G, bins=PRETEST, n_placebo=100)
        sp = summarise(rp, pp); sp["comparison"] = G + " (pre-trend spec)"; allres.append(sp)
        print(f"--- pre-trend spec (reference = weeks <= -21) ---\n{sp.round(3).to_string()}")
        plc.to_csv(OUT / f"c12_placebo_{G}.csv", index=False)
    pd.concat(allres).to_csv(OUT / "c12_main.csv")

    # leave-one-closure-out (steady, long run)
    loo = []
    for sid in real.store_id:
        for G in ["metro", "state"]:
            r, _, _ = fit(M, raw, G=G, excl=(sid,))
            loo.append(dict(drop=sid, G=G, steady=r["steady 13..26"], long=r["long run 27+"], hang=r["hangover 0..12"]))
    loo = pd.DataFrame(loo); loo.to_csv(OUT / "c12_loo.csv", index=False)
    print("\nleave-one-closure-out ranges:"); print(loo.groupby("G")[["hang", "steady", "long"]].agg(["min", "median", "max"]).round(3))

    # sensitivity
    sens = []
    Mu, rawu = panel("units")
    for name, kw, MM, RR in [("K=3", dict(K=3), M, raw), ("all within 20 mi", dict(K=99), M, raw), ("units", {}, Mu, rawu),
                             ("excl. Houston 663", dict(excl=(663,)), M, raw), ("excl. all Houston", dict(excl=(663, 17, 61, 12, 628, 67)), M, raw)]:
        for G in ["metro", "state"]:
            r, _, _ = fit(MM, RR, G=G, **kw); sens.append(dict(spec=name, G=G, **r.to_dict()))
    sens = pd.DataFrame(sens); sens.to_csv(OUT / "c12_sensitivity.csv", index=False); print("\nsensitivity:"); print(sens.round(3).to_string(index=False))

    # cumulative by rank: k nearest (within 25 mi)
    rk = []
    for k in range(1, 9):
        for G in ["metro", "state"]:
            r, pk, _ = fit(M, raw, K=k, G=G, maxd=25.0, n_placebo=30)
            rk.append(dict(k=k, G=G, **(r - pk.mean()).to_dict(), **{f"raw {c}": r[c] for c in r.index}))
    rk = pd.DataFrame(rk); rk.to_csv(OUT / "c12_rank.csv", index=False)
    print("\ncumulative by rank:"); print(rk[["k", "G", "hangover 0..12", "steady 13..26", "long run 27+"]].round(3).to_string(index=False))

    # fine event-time curve with placebo band
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    curves = []
    for ax, G in zip(axes, ["metro", "state"]):
        r, p, _ = fit(M, raw, G=G, bins=FINE, n_placebo=100)
        mid = np.array([np.mean(v) if v[1] < 999 else 42 for v in FINE.values()])
        rp, pp, _ = fit(M, raw, G=G, bins=PRETEST, n_placebo=60)
        ax.errorbar([-15.5], [rp["pre -20..-11"] - pp["pre -20..-11"].mean()], yerr=[1.96 * pp["pre -20..-11"].std()], fmt="D", color="0.3",
                    label="pre-trend check (wks -20..-11)")
        ra = r.values - p.mean().values
        ax.fill_between(mid, ra - 1.96 * p.std().values, ra + 1.96 * p.std().values, color="0.85", label="95% range (placebo spread)")
        ax.plot(mid, ra, "o-", color="C3", lw=2, label="recapture share (placebo-adjusted)")
        ax.axhline(0, color="k", lw=0.6); ax.axvline(-0.5, color="k", ls=":")
        for a, b, lab, col in [(-10, -1, "liquidation", "C1"), (0, 12, "hangover", "C0"), (13, 26, "steady", "C2")]:  # noqa
            ax.axvspan(a - .5, b + .5, color=col, alpha=0.07)
            ax.text((a + b) / 2, 0.95, lab, ha="center", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title({"metro": "Compared with same-metro stores (week x metro effects)",
                      "state": "Compared with same-state stores (week x state effects)"}[G], fontsize=10)
        ax.set_xlabel("weeks relative to closure (bins; last point = 40+); 0 = baseline weeks <= -11")
        curves.append(pd.DataFrame({"G": G, "bin": list(FINE), "mid": mid, "R": r.values, "placebo_mean": p.mean().values,
                                    "R_adj": ra, "placebo_sd": p.std().values}))
    axes[0].set_ylabel("share of closed store's sales\nshowing up in its 5 nearest stores")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "c12_curve.png", dpi=150)
    pd.concat(curves).to_csv(OUT / "c12_curve.csv", index=False)

    # rank chart
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for G, col in [("metro", "C0"), ("state", "C2")]:
        x = rk[rk.G == G]; ax.plot(x.k, x["steady 13..26"], "o-", color=col, label=f"steady 13-26, {G} comparison")
        ax.plot(x.k, x["long run 27+"], "s--", color=col, alpha=0.6, label=f"long run 27+, {G}")
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("number of nearest stores counted as the catchment (within 25 mi)")
    ax.set_ylabel("recapture share (placebo-adjusted)"); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "c12_rank.png", dpi=150)
