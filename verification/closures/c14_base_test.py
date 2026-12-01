"""c14: does the outcome scaling cause the placebo drift?
c12 scales each store by base_s = its mean over UNTREATED weeks. Catchment stores' untreated weeks are early
(pre-closure, before the 2026 decline) while never-treated stores use all weeks -> catchment stores are divided
by a higher number, so the common (declining) week effects hit them with a smaller amplitude. With additive
store + week effects, that mismatch shows up as a residual that rises over time = fake 'recapture'.
Variants: (1) c12 as is; (2) base = each store's mean over ALL weeks (same rule for every store);
(3) log revenue (multiplicative week effects, no base at all); effect read as % lift = R * dose.
Placebo: location-matched fakes (same metro, >=10 mi), 60 draws."""
import numpy as np, pandas as pd, warnings
import c12_recapture_panel as c
warnings.simplefilter("ignore")
rng = np.random.default_rng(14)


def fe(M, Xs, groups, drop, mode):
    X = np.concatenate(Xs, axis=2); Y = M.copy(); Y[drop] = np.nan
    if mode == "c12":
        tr = (X != 0).any(2)
        base = np.array([np.nanmean(np.where(tr[:, s], np.nan, Y[:, s])) for s in range(c.NS)])
        base = np.where(np.isfinite(base) & ((~tr & np.isfinite(Y)).sum(0) >= 6), base, np.nanmean(Y, 0))
        V = Y / base
    elif mode == "allweeks":
        V = Y / np.nanmean(Y, 0)
    else:
        V = np.log(np.where(Y > 0, Y, np.nan))
    ok = np.isfinite(V); tt, ss = np.where(ok)
    y = V[tt, ss]; Z = X[tt, ss, :]
    gid = pd.factorize(pd.Series(groups[ss]).astype(str) + "_" + tt.astype(str))[0]; sid = pd.factorize(ss)[0]
    A = np.column_stack([y, Z]); cnt = {k: np.bincount(g).astype(float) for k, g in (("s", sid), ("g", gid))}
    for _ in range(80):
        for k, g in (("s", sid), ("g", gid)):
            A -= (np.vstack([np.bincount(g, A[:, j], minlength=len(cnt[k])) for j in range(A.shape[1])]).T / cnt[k][:, None])[g]
    keep = np.abs(A[:, 1:]).sum(0) > 1e-9; b = np.full(Z.shape[1], np.nan)
    b[keep] = np.linalg.lstsq(A[:, 1:][:, keep], A[:, 0], rcond=None)[0]
    return b


M, raw = c.panel("revenue_usd")
cent, ci, on = c.R_COL, c.R_IDX, c.ONSET
rows = []
for bins_name, bins in [("main", c.BINS), ("pretest", c.PRETEST)]:
    CH = c.catchments(cent, ci, 5); X, drop, _ = c.design(M, raw, cent, ci, on, CH, bins)
    for G in ["metro", "state"]:
        groups = c.METRO if G == "metro" else c.STATE
        fakes = []
        for r in range(60):
            fc = np.array([rng.choice(np.where(c.COMP & ~c.IS_CLOSED & (c.METRO == c.METRO[x]) & (c.DIST[x] >= 10))[0]) for x in cent])
            FCH = c.catchments(fc, ci, 5); FL = np.array([c.level(raw, a, b_, d) for a, b_, d in zip(fc, ci, on)])
            FX, fd, _ = c.design(M, raw, fc, ci, on, FCH, bins, closed_levels=FL); fakes.append((FX, fd))
        for mode in ["c12", "allweeks", "log"]:
            real = fe(M, [X], groups, drop, mode)
            P = np.array([fe(M, [X, FX], groups, drop | fd, mode)[len(bins):] for FX, fd in fakes])
            for i, b in enumerate(bins):
                rows.append(dict(spec=bins_name, G=G, mode=mode, bin=b, R=real[i], plc_mean=P[:, i].mean(), plc_sd=P[:, i].std(),
                                 R_adj=real[i] - P[:, i].mean()))
            print(bins_name, G, mode, "done", flush=True)
out = pd.DataFrame(rows); out.to_csv(c.OUT / "c14_base_test.csv", index=False)
pd.set_option("display.width", 220)
print(out.pivot_table(index=["spec", "G", "mode"], columns="bin", values=["R", "plc_mean"], sort=False).round(3).to_string())
