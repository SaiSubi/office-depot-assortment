"""06: MAIN RESULT -- how much of a closed store's sales do its nearest Office Depot stores recapture?

Model (store s, week t), estimated by OLS with two sets of fixed effects:

    log(revenue_st) = a_s + g_{G(s),t} + sum_b R_b * X_b,st + e_st

    X_b,st = sum over closures o whose catchment contains s of  d_o * 1[week t is in period b after closure o]
    d_o    = closed store's normal weekly sales / combined normal weekly sales of its catchment
             (normal = mean over weeks -30 .. liquidation onset-1; closures without a clean pre period in the data
              use 0.74 x the state's average comp store, the closed stores' typical relative size)

  a_s             store effect (each store's usual level)
  g_{G,t}         week effect per comparison group: METRO (11 metros within 40 mi of a centre + rest of each state)
                  or STATE. One value per group x week.
  R_b             share of the closed store's sales showing up in its catchment in period b  <-- reported
  catchment       5 nearest same-state stores within 20 mi (stores themselves closing within +-26 wks excluded)
  buffer          6th-8th nearest within 20 mi: weeks -10..+52 dropped (neither treated nor comparison)
  periods b       liquidation -10..-1, hangover 0..12, steady state 13..26 (HEADLINE), long run 27+
                  (weeks relative to the week the closed store's sales collapse; baseline = weeks <= -11)
  sample          weekly store revenue 2025-02-03 .. 2026-10-05; Aug-2026 duplicated weeks dropped; closed stores
                  dropped from 16 weeks before their closure; closures with no store within 20 mi have no catchment
                  and do not enter (Napa, Porterville, Brooksville -> ~0% recapture, see 25-mi cap sensitivity).
  Why logs: week effects act as percentages for big and small stores alike. An earlier version (revenue / store
  baseline) gave catchment stores a pre-decline baseline and drifted upward even for fake closures.
  Interpretation: a catchment store's log change ~ R * d_o; summed over the catchment in dollars = R * closed sales.

Uncertainty: randomization inference. Each real closure gets a fake twin closure (random open comp store in the same
  metro, >= 10 mi away, same date, catchment and dose built the same way); fake terms are estimated alongside the
  real ones; repeated N times. 95% range = R +- 1.96 sd(fake R); the fake mean is reported as a bias check.
Checks: pre-trend (reference <= -21, bin -20..-11), leave-one-closure-out, K=3 / all within 20 mi, 15/25/30-mi caps,
  25 mi without the 3 isolated closures, units, without Houston 663 / all Houston / thin metros, rank chart k=1..8.
Inputs: output/01_store_week.parquet, output/03_closure_events.csv, analysis/data/full_clean/stores_clean.csv
Outputs: output/06_*.csv, output/06_curve.png, output/06_rank.png, output/06_headline.txt
"""
from pathlib import Path
import warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

warnings.simplefilter("ignore", RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent / "output"
N_MAIN, N_CHECK = 200, 40                      # placebo draws: headline / secondary checks
rng = np.random.default_rng(2026)

WEEKS = pd.date_range("2024-10-07", "2026-10-05", freq="W-MON"); T = len(WEEKS)
START = WEEKS.get_loc(pd.Timestamp("2025-02-03"))
AUG = np.asarray((WEEKS >= "2026-08-03") & (WEEKS <= "2026-08-31"))


def hav(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dp, dl = p2 - p1, np.radians(np.asarray(lng2) - lng1)
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


st = pd.read_csv(ROOT / "analysis/data/full_clean/stores_clean.csv", parse_dates=["first_week", "last_week"])
ev = pd.read_csv(OUT / "03_closure_events.csv", parse_dates=["close_week"])
real = ev[~ev.locator_live].reset_index(drop=True)          # 33 verified closures (2 feed drops excluded)
SID = st.store_id.values; NS = len(SID); LAT, LNG, STATE = st.lat.values, st.lng.values, st.state.values
COL = {s: i for i, s in enumerate(SID)}
DIST = np.vstack([hav(LAT[i], LNG[i], LAT, LNG) for i in range(NS)])
COMP = (st.comp_set != "non-comp").values
R_IDX = np.array([WEEKS.get_loc(t) for t in real.close_week]); R_COL = np.array([COL[s] for s in real.store_id])
ONSET = np.array([int(x) if pd.notna(x) else -10 for x in real.liq_onset_rel])
IS_CLOSED = np.isin(SID, real.store_id)
CENTRES = {"Houston": (29.76, -95.37, "TX"), "Dallas-FW": (32.85, -97.0, "TX"), "San Antonio": (29.42, -98.49, "TX"),
           "Austin": (30.27, -97.74, "TX"), "South FL": (26.1, -80.2, "FL"), "Orlando": (28.54, -81.38, "FL"),
           "Tampa Bay": (27.95, -82.6, "FL"), "Jacksonville": (30.33, -81.66, "FL"), "LA": (34.0, -118.1, "CA"),
           "SF Bay": (37.6, -122.1, "CA"), "San Diego": (32.8, -117.1, "CA")}
METRO = np.array([f"rest_{s}" for s in STATE], dtype=object)
for m, (la, lo, s) in CENTRES.items():
    METRO[(hav(la, lo, LAT, LNG) < 40) & (STATE == s)] = m
BINS = {"liquidation (wk -10..-1)": (-10, -1), "hangover (wk 0..12)": (0, 12),
        "steady state (wk 13..26)": (13, 26), "long run (wk 27+)": (27, 999)}
PRETEST = {"pre-trend (wk -20..-11)": (-20, -11)} | BINS
FINE = {"-10..-6": (-10, -6), "-5..-1": (-5, -1)} | {f"{a}..{a + 3}": (a, a + 3) for a in range(0, 40, 4)} | {"40+": (40, 999)}
STEADY = "steady state (wk 13..26)"


def panel(value):
    w = pd.read_parquet(OUT / "01_store_week.parquet")
    M = w.pivot(index="week_start", columns="store_id", values=value).reindex(index=WEEKS, columns=SID)
    for s in st.itertuples():                  # first (partial) week of each store; 4 ramp weeks for later entrants
        ramp = 4 if s.entry_type == "later entry" else 1
        M.loc[M.index < s.first_week + pd.Timedelta(weeks=ramp), s.store_id] = np.nan
    M = M.values.astype(float); raw = M.copy()
    M[AUG] = np.nan; M[:START] = np.nan
    for oi in range(len(R_COL)):
        M[max(R_IDX[oi] - 16, 0):, R_COL[oi]] = np.nan
    return M, raw


def catchments(centres, close_idx, K, maxd=20.0):
    out = []
    for c, ci in zip(centres, close_idx):
        d = DIST[c]; ok = (STATE == STATE[c]) & (np.arange(NS) != c)
        for oj in range(len(R_COL)):
            if abs(R_IDX[oj] - ci) <= 26:
                ok[R_COL[oj]] = False
        idx = np.where(ok)[0]; idx = idx[np.argsort(d[idx])]
        out.append((idx[d[idx] < maxd][:K], idx[d[idx] < 20][K:8] if K < 8 else idx[:0]))
    return out


def level(raw, col, ci, onset):
    a, b = max(ci - 30, 0), ci + onset - 1
    x = raw[a:b + 1, col]; x = x[np.isfinite(x) & ~AUG[a:b + 1]]
    return x.mean() if len(x) >= 4 else np.nan


def design(M, raw, centres, close_idx, onsets, CH, bins, closed_levels=None):
    X = np.zeros((T, NS, len(bins))); drop = np.zeros((T, NS), bool); wk = np.arange(T)
    used = np.zeros(len(centres), bool); nwk = np.zeros((len(centres), len(bins)), int)
    for k, (c, ci, on) in enumerate(zip(centres, close_idx, onsets)):
        catch, buf = CH[k]
        if len(catch) == 0:
            continue
        L0 = closed_levels[k] if closed_levels is not None else level(raw, c, ci, on)
        if not np.isfinite(L0):
            L0 = 0.74 * np.nanmean(raw[START:START + 8][:, (STATE == STATE[c]) & COMP])
        Lk = np.array([level(raw, j, ci, on) for j in catch])
        for i, j in enumerate(catch):
            if not np.isfinite(Lk[i]):
                x = M[np.isfinite(M[:, j]), j][:8]; Lk[i] = x.mean() if len(x) else np.nan
        if not np.isfinite(Lk).all() or Lk.sum() <= 0:
            continue
        dose = L0 / Lk.sum(); rel = wk - ci; used[k] = True
        for bi, (a, b) in enumerate(bins.values()):
            m = (rel >= a) & (rel <= b)
            X[np.ix_(m, catch, [bi])] += dose
            nwk[k, bi] = int((np.isfinite(M[np.ix_(m, catch)]).any(1)).sum())
        drop[np.ix_((rel >= -10) & (rel <= 52), buf)] = True
    return X, drop, used, nwk


def fe_ols(M, Xs, groups, drop):
    """log(y) = a_s + g_{group,t} + X b ; two-way FE by alternating projections, then OLS."""
    X = np.concatenate(Xs, axis=2); Y = M.copy(); Y[drop] = np.nan
    V = np.log(np.where(Y > 0, Y, np.nan)); tt, ss = np.where(np.isfinite(V))
    y = V[tt, ss]; Z = X[tt, ss, :]
    gid = pd.factorize(pd.Series(groups[ss]).astype(str) + "_" + tt.astype(str))[0]; sid = pd.factorize(ss)[0]
    A = np.column_stack([y, Z]); cnt = {k: np.bincount(g).astype(float) for k, g in (("s", sid), ("g", gid))}
    for _ in range(100):
        for k, g in (("s", sid), ("g", gid)):
            A -= (np.vstack([np.bincount(g, A[:, j], minlength=len(cnt[k])) for j in range(A.shape[1])]).T / cnt[k][:, None])[g]
    keep = np.abs(A[:, 1:]).sum(0) > 1e-9; b = np.full(Z.shape[1], np.nan)
    b[keep] = np.linalg.lstsq(A[:, 1:][:, keep], A[:, 0], rcond=None)[0]
    return b, len(y)


def fit(M, raw, K=5, maxd=20.0, bins=BINS, G="metro", excl=(), n_placebo=0):
    keep = [i for i in range(len(R_COL)) if real.store_id[i] not in excl]
    cent, ci, on = R_COL[keep], R_IDX[keep], ONSET[keep]
    X, drop, used, nwk = design(M, raw, cent, ci, on, catchments(cent, ci, K, maxd), bins)
    Mx = M.copy()
    for i in set(range(len(R_COL))) - set(keep):      # excluded closures: drop their catchment/buffer weeks -30..+52
        (c0, b0), = catchments([R_COL[i]], [R_IDX[i]], K, maxd)
        rel = np.arange(T) - R_IDX[i]; Mx[np.ix_((rel >= -30) & (rel <= 52), np.r_[c0, b0].astype(int))] = np.nan
    groups = METRO if G == "metro" else STATE
    b, nobs = fe_ols(Mx, [X], groups, drop)
    info = dict(closures=int(used.sum()), obs=nobs,
                **{f"closures in {k}": int((nwk[used, i] >= 4).sum()) for i, k in enumerate(bins)})
    plc = []
    for _ in range(n_placebo):
        fc = np.array([rng.choice(np.where(COMP & ~IS_CLOSED & (METRO == METRO[c]) & (DIST[c] >= 10))[0]) for c in cent])
        FL = np.array([level(raw, a, b_, d) for a, b_, d in zip(fc, ci, on)])
        FX, fdrop, _, _ = design(M, raw, fc, ci, on, catchments(fc, ci, K, maxd), bins, closed_levels=FL)
        plc.append(fe_ols(Mx, [X, FX], groups, drop | fdrop)[0][len(bins):])
    return pd.Series(b, index=list(bins)), pd.DataFrame(plc, columns=list(bins)), info


def table(r, p, label):
    t = pd.DataFrame({"R": r})
    if len(p):
        sd = p.std()
        t["lo95"], t["hi95"] = r - 1.96 * sd, r + 1.96 * sd
        t["placebo_mean (bias check)"], t["placebo_sd"] = p.mean(), sd
        t["p (vs placebo)"] = [(np.abs(p[c] - p[c].mean()) >= abs(r[c] - p[c].mean())).mean() for c in r.index]
    t.insert(0, "comparison", label)
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
    M, raw = panel("revenue_usd")
    log = []

    # 1. main result + pre-trend check
    main, pre, infos = [], [], []
    for G in ["metro", "state"]:
        r, p, info = fit(M, raw, G=G, n_placebo=N_MAIN); main.append(table(r, p, G)); infos.append(dict(comparison=G, **info))
        r2, p2, _ = fit(M, raw, G=G, bins=PRETEST, n_placebo=N_MAIN // 2); pre.append(table(r2, p2, G))
        print(f"[main] {G} done", flush=True)
    main, pre, infos = pd.concat(main), pd.concat(pre), pd.DataFrame(infos)
    main.to_csv(OUT / "06_main.csv"); pre.to_csv(OUT / "06_pretrend.csv"); infos.to_csv(OUT / "06_sample.csv", index=False)
    log += ["MAIN RESULT: share of a closed store's sales recaptured by its 5 nearest stores (within 20 mi)",
            main.round(3).to_string(), "", "sample:", infos.to_string(index=False), "",
            "PRE-TREND CHECK (baseline = weeks <= -21; the wk -20..-11 row should be ~0)", pre.round(3).to_string(), ""]

    # 2. leave-one-closure-out
    loo = []
    for sid in real.store_id:
        for G in ["metro", "state"]:
            r, _, _ = fit(M, raw, G=G, excl=(sid,)); loo.append(dict(dropped=sid, comparison=G, **r.to_dict()))
    loo = pd.DataFrame(loo); loo.to_csv(OUT / "06_loo.csv", index=False)
    log += ["LEAVE-ONE-CLOSURE-OUT (min / median / max)", loo.groupby("comparison")[list(BINS)].agg(["min", "median", "max"]).round(3).T.to_string(), ""]
    print("[loo] done", flush=True)

    # 3. sensitivity
    Mu, rawu = panel("units")
    houston = tuple(real.store_id[METRO[R_COL] == "Houston"])
    thin = tuple(real.store_id[np.isin(METRO[R_COL], ["Austin", "Jacksonville", "Orlando"])])
    isolated = (948, 6567, 2162)
    specs = [("main (5 nearest within 20 mi)", {}, M, raw), ("3 nearest", dict(K=3), M, raw), ("all within 20 mi", dict(K=99), M, raw),
             ("cap 15 mi", dict(maxd=15.0), M, raw), ("cap 25 mi", dict(maxd=25.0), M, raw),
             ("cap 25 mi without 3 isolated closures", dict(maxd=25.0, excl=isolated), M, raw), ("cap 30 mi", dict(maxd=30.0), M, raw),
             ("units instead of revenue", {}, Mu, rawu), ("without Houston 663", dict(excl=(663,)), M, raw),
             ("without all Houston closures", dict(excl=houston), M, raw),
             ("without thin metros (Austin, Jacksonville, Orlando)", dict(excl=thin), M, raw)]
    sens = []
    for name, kw, MM, RR in specs:
        for G in ["metro", "state"]:
            r, p, info = fit(MM, RR, G=G, n_placebo=N_CHECK, **kw)
            sens.append(dict(spec=name, comparison=G, closures=info["closures"], **r.to_dict(),
                             steady_placebo_mean=p[STEADY].mean(), steady_placebo_sd=p[STEADY].std()))
        print(f"[sens] {name} done", flush=True)
    sens = pd.DataFrame(sens); sens.to_csv(OUT / "06_sensitivity.csv", index=False)
    log += ["SENSITIVITY", sens.round(3).to_string(index=False), ""]

    # 4. rank chart: how many nearest stores does recapture spread over?
    rk = []
    for k in range(1, 9):
        for G in ["metro", "state"]:
            r, p, _ = fit(M, raw, K=k, G=G, n_placebo=N_CHECK)
            rk.append(dict(k=k, comparison=G, **r.to_dict(), steady_sd=p[STEADY].std(), steady_placebo_mean=p[STEADY].mean()))
        print(f"[rank] k={k} done", flush=True)
    rk = pd.DataFrame(rk); rk.to_csv(OUT / "06_rank.csv", index=False)
    log += ["CUMULATIVE BY RANK (k nearest within 20 mi)", rk[["k", "comparison", "hangover (wk 0..12)", STEADY, "long run (wk 27+)", "steady_sd"]].round(3).to_string(index=False), ""]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for G, col in [("metro", "C0"), ("state", "C2")]:
        x = rk[rk.comparison == G]
        ax.errorbar(x.k + (0.06 if G == "state" else -0.06), x[STEADY], yerr=1.96 * x.steady_sd, fmt="o-", color=col, capsize=2,
                    label=f"steady state, {G} comparison")
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("number of nearest stores (within 20 mi) counted")
    ax.set_ylabel("share of closed store's sales\nrecaptured (weeks 13-26)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "06_rank.png", dpi=150)

    # 5. recapture curve over time
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True); curves = []
    for ax, G in zip(axes, ["metro", "state"]):
        r, p, _ = fit(M, raw, G=G, bins=FINE, n_placebo=N_MAIN // 2)
        rp = pre[pre.comparison == G].loc["pre-trend (wk -20..-11)"]
        mid = np.array([np.mean(v) if v[1] < 999 else 42 for v in FINE.values()])
        ax.fill_between(mid, r.values - 1.96 * p.std().values, r.values + 1.96 * p.std().values, color="0.85", label="95% range (placebo)")
        ax.plot(mid, r.values, "o-", color="C3", lw=2, label="recapture share")
        ax.errorbar([-15.5], [rp.R], yerr=[1.96 * rp.placebo_sd], fmt="D", color="0.3", label="pre-trend check (wk -20..-11)")
        ax.axhline(0, color="k", lw=0.6); ax.axvline(-0.5, color="k", ls=":")
        for a, b, lab, col in [(-10, -1, "liquidation", "C1"), (0, 12, "hangover", "C0"), (13, 26, "steady state", "C2")]:
            ax.axvspan(a - .5, b + .5, color=col, alpha=0.07)
            ax.text((a + b) / 2, 0.95, lab, ha="center", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title({"metro": "Compared with stores in the same metro", "state": "Compared with stores in the same state"}[G], fontsize=10)
        ax.set_xlabel("weeks relative to closure (last point = 40+)")
        curves.append(pd.DataFrame({"comparison": G, "bin": list(FINE), "mid": mid, "R": r.values,
                                    "placebo_mean": p.mean().values, "placebo_sd": p.std().values}))
    axes[0].set_ylabel("share of closed store's sales\nshowing up in its 5 nearest stores")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "06_curve.png", dpi=150)
    pd.concat(curves).to_csv(OUT / "06_curve.csv", index=False)

    txt = "\n".join(log); (OUT / "06_headline.txt").write_text(txt); print(txt)
