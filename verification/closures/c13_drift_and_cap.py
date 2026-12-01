"""c13: two follow-ups to c12.
(1) Is the placebo drift "clustered stores vs isolated stores"? Drop stores with no other store within 20 mi
    (and, stricter, fewer than 3) from the panel so every comparison store is itself catchment-type; if the fake
    closures' drift disappears, the explanation holds and the result no longer needs the placebo adjustment.
(2) Why does the level move between a 20-mi and 25-mi cap? Rank chart redone at the 20-mi cap (k = 1..8), plus
    the K=5 headline at 15 / 20 / 25 / 30 mi caps, all placebo-adjusted.
Outputs: output/c13_isolated.csv, output/c13_rank20.csv, output/c13_cap.csv, output/c13_rank20.png
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import c12_recapture_panel as c

M, raw = c.panel("revenue_usd")
nb = (c.DIST < 20).sum(1) - 1          # other stores (any, same-state or not; all within 20 mi are same state here)
print("stores by # other stores within 20 mi:", pd.cut(nb, [-1, 0, 2, 5, 100]).value_counts().sort_index().to_dict())

rows = []
for name, keep in [("all stores", np.ones(c.NS, bool)), ("drop isolated (0 within 20 mi)", nb >= 1),
                   ("drop sparse (<3 within 20 mi)", nb >= 3)]:
    MM = M.copy(); MM[:, ~keep] = np.nan
    for G in ["metro", "state"]:
        r, p, used = c.fit(MM, raw, G=G, n_placebo=100)
        for b in r.index:
            rows.append(dict(panel=name, G=G, bin=b, R=r[b], placebo_mean=p[b].mean(), placebo_sd=p[b].std(),
                             R_adj=r[b] - p[b].mean(), n_stores=int(keep.sum()), closures=used))
        print(f"{name:<32}{G:<6} R={r.round(3).to_dict()}\n{'':<38}placebo mean={p.mean().round(3).to_dict()}")
iso = pd.DataFrame(rows); iso.to_csv(c.OUT / "c13_isolated.csv", index=False)

cap = []
for maxd in [15.0, 20.0, 25.0, 30.0]:
    for G in ["metro", "state"]:
        r, p, used = c.fit(M, raw, K=5, G=G, maxd=maxd, n_placebo=60)
        CH = c.catchments(c.R_COL, c.R_IDX, 5, maxd)
        cap.append(dict(maxd=maxd, G=G, closures=used, mean_catch=np.mean([len(x[0]) for x in CH]),
                        **{f"raw {b}": r[b] for b in r.index}, **{f"adj {b}": r[b] - p[b].mean() for b in r.index},
                        sd_steady=p["steady 13..26"].std()))
        print(f"cap {maxd:>4} {G:<6} closures {used} mean catchment {cap[-1]['mean_catch']:.1f} "
              f"steady raw {r['steady 13..26']:.3f} adj {cap[-1]['adj steady 13..26']:.3f}")
cap = pd.DataFrame(cap); cap.to_csv(c.OUT / "c13_cap.csv", index=False)

rk = []
for k in range(1, 9):
    for G in ["metro", "state"]:
        r, p, _ = c.fit(M, raw, K=k, G=G, maxd=20.0, n_placebo=60)
        rk.append(dict(k=k, G=G, **{b: r[b] - p[b].mean() for b in r.index}, sd_steady=p["steady 13..26"].std()))
        print(f"k={k} {G:<6} adj steady {rk[-1]['steady 13..26']:.3f} long {rk[-1]['long run 27+']:.3f}")
rk = pd.DataFrame(rk); rk.to_csv(c.OUT / "c13_rank20.csv", index=False)

fig, ax = plt.subplots(figsize=(6.4, 3.9))
for G, col in [("metro", "C0"), ("state", "C2")]:
    x = rk[rk.G == G]
    ax.errorbar(x.k + (0.05 if G == "state" else -0.05), x["steady 13..26"], yerr=1.96 * x.sd_steady, fmt="o-", color=col,
                capsize=2, label=f"steady state (13-26 wks), {G} comparison")
    ax.plot(x.k, x["long run 27+"], "s--", color=col, alpha=0.5, label=f"long run (27+ wks), {G}")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("number of nearest stores (within 20 mi) counted as the catchment")
ax.set_ylabel("share of closed store's sales recaptured\n(placebo-adjusted)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(c.OUT / "c13_rank20.png", dpi=150)
