"""c11: closure recapture v2 -- catchment-level, two comparison pools, three comparison methods.

Design (agreed 2026-11-26):
  * Event week 0 = week the closed store's sales collapse (c02 close_week).
  * Clean pre period: from max(close-52 wks, 2025-02-03) to just before the store's own liquidation onset
    (onset-1, or -11 if no onset detected; never later than -8). Aug-2026 duplicated weeks dropped everywhere.
  * Catchment = the K=5 nearest same-state stores within 20 mi of the closed store (open through the window,
    >=90% weekly coverage), summed in DOLLARS. Weeks in which a catchment store is within 20 mi of ANOTHER
    closure's [-16, +26] window are dropped.
  * Comparison pools (stores never near another closure during the window, full data on analysis weeks):
      A "metro ring": same state, 10-40 mi from the closed store, not among the 8 nearest stores, not in catchment
                      -> moves with the local metro, may absorb a little recapture (conservative)
      B "far pool":   same state, >= 40 mi -> cannot be recapturing, exposed to metro drift
  * Methods, each on series scaled by their own pre-period mean: avg (all pool stores), twins (5 best pre-shape
    matches), synth (non-negative weights summing to 1, least squares on pre weeks).
  * Holdout: fit on pre weeks except the last 4, score error on those 4 (in units of the closed store's weekly
    sales) -> which pool/method predicts best.
  * Recapture(window) = sum over weeks (catchment actual - comparison) / sum over weeks closed store's
    would-have-sold (its pre mean x far-pool index). Windows: liquidation (onset..-1), hangover 0..12,
    steady 13..26 (headline).
  * Pooling: dollar-weighted ratio of sums; also precision-weighted (1 / pre-fit residual variance).
  * Inference: bootstrap over events; placebo = identical pipeline around open comp stores (not near any closure)
    at real closure dates; cumulative-by-rank check (k = 1..8 nearest within 25 mi); leave-one-out; K=3 /
    all-within-20 / units / excl. 663 sensitivity.
Outputs: output/c11_*.csv, output/c11_*.png
"""
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from clib import hav, WEEKS, OUT, D

rng = np.random.default_rng(11)
T = len(WEEKS)
AUG = np.asarray((WEEKS >= "2026-08-03") & (WEEKS <= "2026-08-31"))
START = WEEKS.get_loc(pd.Timestamp("2025-02-03"))
st = pd.read_csv(D / "full_clean/stores_clean.csv", parse_dates=["first_week", "last_week"])
ev = pd.read_csv(OUT / "c02_events.csv", parse_dates=["close_week"])
real = ev[~ev.locator_live].reset_index(drop=True)
SID = st.store_id.values; LAT, LNG, STATE = st.lat.values, st.lng.values, st.state.values
COL = {s: i for i, s in enumerate(SID)}
R_IDX = np.array([WEEKS.get_loc(t) for t in real.close_week]); R_COL = np.array([COL[s] for s in real.store_id])
DIST = np.vstack([hav(LAT[i], LNG[i], LAT, LNG) for i in range(len(SID))])
COMP = (st.comp_set != "non-comp").values


def _nearest(oi, k):
    c = R_COL[oi]; d = DIST[c]
    ok = (STATE == STATE[c]) & (np.arange(len(SID)) != c) & (d < 20)
    # other stores closing around the same time are not part of its catchment
    for oj in range(len(R_COL)):
        if oj != oi and abs(R_IDX[oj] - R_IDX[oi]) <= 26:
            ok[R_COL[oj]] = False
    idx = np.where(ok)[0]
    return idx[np.argsort(d[idx])][:k]


OCATCH = [set(_nearest(oi, 5)) for oi in range(len(R_COL))]   # where another closure's recapture can land
ONEAR8 = [set(_nearest(oi, 8)) for oi in range(len(R_COL))]   # buffer: never use as comparison store
POOLS, METHODS = ["A_ring", "B_far"], ["avg", "twins", "synth"]
VERSIONS = [f"{p}|{m}" for p in POOLS for m in METHODS]
WIN = {"liq": None, "hang": (0, 12), "steady": (13, 26)}


def panel(value):
    w = pd.read_parquet(OUT / "c00_store_week.parquet")
    M = w.pivot(index="week_start", columns="store_id", values=value).reindex(index=WEEKS, columns=SID)
    for s in st.itertuples():
        ramp = 4 if s.entry_type == "later entry" else 1
        M.loc[M.index < s.first_week + pd.Timedelta(weeks=ramp), s.store_id] = np.nan
    M = M.values.astype(float); M[AUG] = np.nan
    return M


def predict(y, X, F, method):
    """comparison series for y from donor matrix X, fitted on boolean week mask F (scaled-shape matching)."""
    Xn = X / X[F].mean(0); yn = y / y[F].mean()
    if method == "avg":
        p = Xn.mean(1)
    elif method == "twins":
        r = np.sqrt(((Xn[F] - yn[F, None]) ** 2).mean(0)); p = Xn[:, np.argsort(r)[:5]].mean(1)
    else:
        lam = 10.0; A = np.vstack([Xn[F], lam * np.ones(X.shape[1])]); b = np.r_[yn[F], lam]
        wts = lsq_linear(A, b, bounds=(0, 1)).x; p = Xn @ wts
    return p * (y[F].mean() / p[F].mean())


def run_event(M, foc_col, e_idx, pe_rel, K=5, maxd=20.0, closed=None):
    """One (real or fake) closure. closed = weekly series used as the closed store (real: its own sales).
    Returns dict with per-version results, or None (reason in 'why')."""
    state = STATE[foc_col]; d = DIST[foc_col]
    lo, hi = max(e_idx - 52, START), min(e_idx + 26, T - 1)
    weeks = np.arange(T); in_win = (weeks >= lo) & (weeks <= hi); rel = weeks - e_idx
    same = STATE == state
    others = np.array([c != foc_col for c in R_COL])
    closing = np.zeros(len(SID), bool); closing[R_COL[others & (R_IDX - 16 <= hi)]] = True
    near_other = np.zeros(len(SID), bool); contam_src = []
    for oi in np.where(others)[0]:
        a, b = R_IDX[oi] - 10, R_IDX[oi] + 26          # other closure's liquidation .. steady state
        if b >= lo and a <= hi:
            near_other[list(ONEAR8[oi])] = True; contam_src.append(oi)
    okwk = in_win & ~AUG
    cov = np.isfinite(M[okwk]).mean(0)
    base = same & ~closing & (np.arange(len(SID)) != foc_col)
    cand = np.where(base & (cov >= 0.9) & (d < maxd))[0]
    catch = cand[np.argsort(d[cand])][:K]
    out = dict(foc=SID[foc_col], n_catch=len(catch), catch_mi=round(d[catch].max(), 1) if len(catch) else np.nan)
    if len(catch) == 0:
        out["why"] = "no catchment store"; return out
    # weeks contaminated by another closure whose own catchment shares a store with ours:
    # earlier closure -> our usable weeks start after its hangover (+12); later closure -> stop at its liquidation (-10)
    contam = np.zeros(T, bool)
    for oi in contam_src:
        if OCATCH[oi] & set(catch):
            ro = weeks - R_IDX[oi]
            contam |= (ro <= 12) if R_IDX[oi] < e_idx else (ro >= -10)
    V = okwk & ~contam & np.isfinite(M[:, catch]).all(1)
    pre = V & (rel <= pe_rel) & np.isfinite(closed)
    if pre.sum() < 8:
        out["why"] = f"pre weeks {pre.sum()} < 8"; return out
    rank = np.empty(len(SID)); order = np.where(base)[0][np.argsort(d[base])]; rank[:] = 1e9; rank[order] = np.arange(len(order))
    full = np.isfinite(M[V]).all(0) & np.isfinite(M[pre]).all(0)
    pool = {"A_ring": np.where(base & ~near_other & full & (d >= 10) & (d < 40) & (rank >= 8) & ~np.isin(np.arange(len(SID)), catch))[0],
            "B_far": np.where(base & ~near_other & full & (d >= 40))[0]}
    out.update(n_A=len(pool["A_ring"]), n_B=len(pool["B_far"]), n_pre=int(pre.sum()), contam_wks=int((contam & in_win).sum()))
    y = M[:, catch].sum(1)
    # closed store's would-have-sold: its pre mean x far-pool (else ring) average index
    dp = pool["B_far"] if len(pool["B_far"]) >= 5 else pool["A_ring"]
    if len(dp) < 3:
        out["why"] = "too few comparison stores"; return out
    Xd = M[:, dp]; idx = (Xd / Xd[pre].mean(0)).mean(1)
    cbar = closed[pre].mean(); ccf = cbar * idx / idx[pre].mean()
    out.update(cbar=cbar, catch_pre=y[pre].mean())
    prew = np.where(pre)[0]; H = np.zeros(T, bool); H[prew[-4:]] = True; F = pre & ~H
    res = {}
    for v in VERSIONS:
        pn, m = v.split("|")
        P = pool[pn]
        if len(P) < (5 if m != "avg" else 3):
            continue
        X = M[:, P]
        hold = np.nan
        if F.sum() >= 6:
            cfh = predict(y, X, F, m); hold = np.sqrt(np.mean(((y[H] - cfh[H]) / cbar) ** 2))
        cf = predict(y, X, pre, m)
        gap = np.where(V, y - cf, np.nan)
        r = dict(hold=hold, pre_sd=np.nanstd(gap[pre] / cbar), gap=gap, ccf=np.where(V, ccf, np.nan))
        for wn, wr in WIN.items():
            a, b = (pe_rel + 1, -1) if wn == "liq" else wr
            m_ = V & (rel >= a) & (rel <= b)
            r[f"num_{wn}"] = np.nansum(gap[m_]); r[f"den_{wn}"] = np.nansum(ccf[m_]); r[f"n_{wn}"] = int(m_.sum())
        res[v] = r
    out["res"] = res; out["rel"] = rel; out["why"] = ""
    return out


def pe_of(row):
    pe = (row.liq_onset_rel - 1) if pd.notna(row.liq_onset_rel) else -11
    return int(min(pe, -8))


def run_all(M, events, **kw):
    outs = {}
    for r in events.itertuples():
        c = COL[r.store_id]
        outs[r.store_id] = run_event(M, c, WEEKS.get_loc(r.close_week), pe_of(r), closed=M[:, c].copy(), **kw)
    return outs


def table(outs, version, wn, min_n):
    rows = []
    for k, o in outs.items():
        if not o or o.get("why") or version not in o["res"]:
            continue
        r = o["res"][version]
        if r[f"n_{wn}"] >= min_n and r[f"den_{wn}"] > 0:
            rows.append(dict(event=k, num=r[f"num_{wn}"], den=r[f"den_{wn}"], R=r[f"num_{wn}"] / r[f"den_{wn}"], pre_sd=r["pre_sd"]))
    return pd.DataFrame(rows)


MIN_N = {"liq": 3, "hang": 6, "steady": 8}


def pooled(t, B=2000):
    if len(t) == 0:
        return dict(n=0)
    est = t.num.sum() / t.den.sum()
    wts = 1 / np.maximum(t.pre_sd, 0.05) ** 2; pw = np.sum(wts * t.R) / wts.sum()
    bs = [(lambda s: s.num.sum() / s.den.sum())(t.iloc[rng.integers(0, len(t), len(t))]) for _ in range(B)]
    return dict(n=len(t), est=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), prec_w=pw, median_event=t.R.median())


if __name__ == "__main__":
    M = panel("revenue_usd")
    use = ev[~ev.locator_live & (ev.n_pre_win >= 0)]
    outs = run_all(M, use)
    # ---- event coverage log
    cov_rows = []
    for k, o in outs.items():
        r = dict(event=k, why=o.get("why"), n_catch=o.get("n_catch"), catch_mi=o.get("catch_mi"), n_pre=o.get("n_pre"),
                 n_A=o.get("n_A"), n_B=o.get("n_B"), contam_wks=o.get("contam_wks"))
        for v in VERSIONS:
            if o.get("res") and v in o["res"]:
                x = o["res"][v]
                r[f"hold_{v}"] = x["hold"]
                for wn in WIN:
                    r[f"R_{wn}_{v}"] = x[f"num_{wn}"] / x[f"den_{wn}"] if x[f"den_{wn}"] > 0 else np.nan
                    r[f"n_{wn}"] = x[f"n_{wn}"]
        cov_rows.append(r)
    E = pd.DataFrame(cov_rows).merge(ev[["store_id", "city", "state", "close_week"]], left_on="event", right_on="store_id")
    E.to_csv(OUT / "c11_event_results.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(E[["event", "city", "state", "close_week", "why", "n_catch", "catch_mi", "n_pre", "n_A", "n_B", "contam_wks", "n_hang", "n_steady"]].to_string(index=False))

    # ---- holdout: which pool/method predicts best
    hcols = [f"hold_{v}" for v in VERSIONS]
    Hh = E[hcols].dropna()
    print(f"\nholdout error (rmse over last 4 pre weeks, in closed-store weeks), events with all versions = {len(Hh)}")
    print(pd.DataFrame({"median": Hh.median(), "mean": Hh.mean(), "wins": Hh.idxmin(axis=1).value_counts().reindex(hcols).fillna(0)}).round(3))

    # ---- placebo fakes: open comp stores not near any closure in their window, at real closure dates
    print("\nplacebo ...")
    fakes = {}
    pool_ev = use.reset_index(drop=True)
    tries = 0
    while len(fakes) < 250 and tries < 2000:
        tries += 1
        r = pool_ev.iloc[rng.integers(len(pool_ev))]
        e_idx = WEEKS.get_loc(r.close_week)
        c = rng.choice(np.where(COMP & (STATE == r.state) & ~np.isin(SID, real.store_id))[0])
        near = any((DIST[R_COL[oi]][c] < 20) and (R_IDX[oi] + 26 >= e_idx - 52) and (R_IDX[oi] - 16 <= e_idx + 26) for oi in range(len(real)))
        if near:
            continue
        o = run_event(M, c, e_idx, -11, closed=M[:, c].copy())
        if o and not o.get("why"):
            fakes[f"f{tries}_{SID[c]}"] = o
    print("placebo events:", len(fakes))

    # ---- pooled results per version and window
    S = []
    for v in VERSIONS:
        for wn in WIN:
            t = table(outs, v, wn, MIN_N[wn]); p = pooled(t)
            tf = table(fakes, v, wn, MIN_N[wn])
            if p["n"] and len(tf):
                sims = [(lambda s: s.num.sum() / s.den.sum())(tf.iloc[rng.integers(0, len(tf), p["n"])]) for _ in range(2000)]
                p.update(plc_lo=np.percentile(sims, 2.5), plc_hi=np.percentile(sims, 97.5), plc_mean=np.mean(sims),
                         p_one_sided=np.mean(np.array(sims) >= p["est"]))
            S.append(dict(version=v, window=wn, **p))
    S = pd.DataFrame(S); S.to_csv(OUT / "c11_summary.csv", index=False)
    print("\npooled recapture (dollar-weighted), 95% bootstrap CI over events, placebo band for same #events:")
    print(S.round(3).to_string(index=False))

    # ---- per-event steady-state recapture, both pools (twins)
    for v in ["A_ring|twins", "B_far|twins", "A_ring|synth", "B_far|synth"]:
        t = table(outs, v, "steady", 8)
        print(f"\n{v} steady per event:", t.set_index("event").R.round(3).to_dict())

    # ---- leave-one-out + excl 663, steady, twins both pools
    print()
    for v in ["A_ring|twins", "B_far|twins", "A_ring|avg", "B_far|avg"]:
        t = table(outs, v, "steady", 8)
        loo = [t[t.event != e].num.sum() / t[t.event != e].den.sum() for e in t.event]
        x = t[t.event != 663]
        print(f"{v:<14} steady LOO range [{min(loo):+.3f}, {max(loo):+.3f}]  excl.663 {x.num.sum() / x.den.sum():+.3f}")

    # ---- sensitivity: K=3, all within 20, units
    print("\nsensitivity (steady, pooled):")
    sens = []
    for name, kw, MM in [("K=3", dict(K=3), M), ("all within 20 mi", dict(K=99), M), ("units", {}, panel("units"))]:
        o2 = run_all(MM, use, **kw)
        for v in ["A_ring|twins", "B_far|twins", "A_ring|avg", "B_far|avg"]:
            for wn in ["hang", "steady"]:
                p = pooled(table(o2, v, wn, MIN_N[wn])); sens.append(dict(spec=name, version=v, window=wn, **p))
    sens = pd.DataFrame(sens); sens.to_csv(OUT / "c11_sensitivity.csv", index=False); print(sens.round(3).to_string(index=False))

    # ---- cumulative by rank (k nearest within 25 mi), steady
    print("\ncumulative recapture by # nearest stores included (within 25 mi), steady:")
    rk = []
    for k in range(1, 9):
        o2 = run_all(M, use, K=k, maxd=25.0)
        for v in ["A_ring|twins", "B_far|twins"]:
            p = pooled(table(o2, v, "steady", 8), B=500); rk.append(dict(k=k, version=v, **p))
    rk = pd.DataFrame(rk); rk.to_csv(OUT / "c11_rank.csv", index=False); print(rk.round(3).to_string(index=False))

    # ---- curve: pooled gap share by event week, plus placebo band
    def curve(o_, v):
        rows = []
        for k, o in o_.items():
            if not o or o.get("why") or v not in o["res"]:
                continue
            r = o["res"][v]
            rows.append(pd.DataFrame({"ev": k, "rel": o["rel"], "gap": r["gap"], "ccf": r["ccf"]}))
        x = pd.concat(rows).dropna(); x = x[(x.rel >= -40) & (x.rel <= 26)]
        return x
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    curves = []
    for ax, v in zip(axes, ["A_ring|twins", "B_far|twins"]):
        x = curve(outs, v); g = x.groupby("rel")[["gap", "ccf"]].sum(); c = (g.gap / g.ccf)
        c4 = c.rolling(4, center=True, min_periods=2).mean()
        xf = curve(fakes, v); keys = xf.ev.unique(); nev = x.ev.nunique(); band = []
        for _ in range(300):
            ks = rng.choice(keys, nev); s = pd.concat([xf[xf.ev == k] for k in ks]).groupby("rel")[["gap", "ccf"]].sum()
            band.append((s.gap / s.ccf).rolling(4, center=True, min_periods=2).mean())
        band = pd.concat(band, axis=1)
        ax.fill_between(band.index, band.quantile(0.025, axis=1), band.quantile(0.975, axis=1), color="0.85", label="placebo 95% (no closure)")
        ax.plot(c4.index, c4.values, color="C3", lw=2.2, label=f"closures (n={nev}), 4-wk avg")
        ax.axhline(0, color="k", lw=0.6); ax.axvline(-0.5, color="k", ls=":", lw=1)
        for a, b, lab in [(-10, -1, "liquidation"), (0, 12, "hangover"), (13, 26, "steady state")]:
            ax.axvspan(a - 0.5, b + 0.5, color={"liquidation": "C1", "hangover": "C0", "steady state": "C2"}[lab], alpha=0.06)
            ax.text((a + b) / 2, 0.95, lab, ha="center", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title({"A_ring|twins": "Comparison: same-metro ring (10-40 mi), twins", "B_far|twins": "Comparison: far pool (40+ mi), twins"}[v], fontsize=10)
        ax.set_xlabel("weeks relative to closure (0 = sales collapse)"); ax.legend(fontsize=8, loc="lower left")
        curves.append(c.rename(v))
    axes[0].set_ylabel("extra catchment sales\n/ closed store's would-have-sold")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout(); fig.savefig(OUT / "c11_curve.png", dpi=150)
    pd.concat(curves, axis=1).to_csv(OUT / "c11_curve.csv")

    # ---- example events: catchment actual vs comparison
    ex = [k for k in [6268, 945, 17, 2706] if outs.get(k) and not outs[k].get("why")][:4]
    fig, axes = plt.subplots(len(ex), 1, figsize=(10, 2.6 * len(ex)))
    for ax, k in zip(np.atleast_1d(axes), ex):
        o = outs[k]; c = COL[k]
        rel = o["rel"]
        ax.set_title(f"{k} {ev.set_index('store_id').city[k]} ({o['n_catch']} catchment stores within {o['catch_mi']} mi)", fontsize=9)
        for v, col in [("A_ring|twins", "C0"), ("B_far|twins", "C2")]:
            if v in o["res"]:
                r = o["res"][v]
                ax.plot(rel, r["gap"] / o["cbar"], color=col, lw=1.2, label=f"gap vs {v.split('|')[0]}")
        ax.axhline(0, color="k", lw=0.5); ax.axvline(-0.5, color="k", ls=":"); ax.set_xlim(-45, 27)
        ax.set_ylabel("gap / closed wk sales", fontsize=8); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "c11_examples.png", dpi=140)

    # ---- liquidation stock-up (units): extra units in weeks of normal sales, all real closures with a pre period
    MU = panel("units"); su = []
    for r in real.itertuples():
        c = COL[r.store_id]; e_idx = WEEKS.get_loc(r.close_week); pe = pe_of(r)
        rel = np.arange(T) - e_idx
        far = np.where((STATE == STATE[c]) & (DIST[c] >= 40) & np.isfinite(MU[(rel >= -30) & (rel <= -1)]).all(0) & ~np.isin(SID, real.store_id))[0]
        pre = (rel <= pe) & (rel >= max(-52, START - e_idx)) & np.isfinite(MU[:, c]) & ~AUG
        if pre.sum() < 6 or len(far) < 5:
            continue
        idx = (MU[:, far] / MU[pre][:, far].mean(0)).mean(1); cf = MU[pre, c].mean() * idx / idx[pre].mean()
        liq = (rel > pe) & (rel <= -1) & ~AUG
        su.append(dict(store=r.store_id, onset=pe + 1, extra_units_in_normal_weeks=np.nansum(MU[liq, c] - cf[liq]) / MU[pre, c].mean()))
    su = pd.DataFrame(su); su.to_csv(OUT / "c11_stockup.csv", index=False)
    print("\nliquidation stock-up, extra units in weeks of normal sales:", su.extra_units_in_normal_weeks.describe().round(1).to_dict())
