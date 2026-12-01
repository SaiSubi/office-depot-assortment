"""c06: decision-tool sketch + threat checks.
Tool: predicted recapture R(X) = theta * (1 - exp(-A_X)), A_X = sum over same-state open stores <40 mi of exp(-d/5mi)
(accessibility of remaining stores; saturating so dense metros cannot exceed theta). theta fitted on event-level
recapture (c03 main, 0-40 mi, excl. 663) and validated leave-one-closure-out vs a constant-recapture model.
Chain revenue lost if X closes = X's weekly revenue (2026) x (1 - R(X)) x 52.
Threats: selection (closed vs open store size/trend/density), closure timing (season), receivers' size.
Output: output/c06_tool_open_stores.csv, output/c06_tool_validation.csv, output/c06_threats.txt
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from clib import *
st, ev, real, W = load()
S = pd.read_csv(OUT / "c03_event_recapture.csv"); S = S[~S.event.isin([129, 663])]
S["R040"] = S[["R_0-5", "R_5-10", "R_10-20", "R_20-40"]].sum(1); S["R020"] = S[["R_0-5", "R_5-10", "R_10-20"]].sum(1)
openst = st[~st.store_id.isin(real.store_id)]
def access(lat, lng, state, excl, lam=5):
    o = openst[(openst.state == state) & (openst.store_id != excl)]
    d = hav(lat, lng, o.lat.values, o.lng.values); d = d[d < 40]
    return np.exp(-d / lam).sum(), (d.min() if len(d) else np.inf), (d < 10).sum()
ev_i = ev.set_index("store_id")
S[["A", "nearest", "n10"]] = [access(ev_i.lat[e], ev_i.lng[e], ev_i.state[e], e) for e in S.event]
val = []
for ycol in ["R040", "R020"]:
    y, A = S[ycol].values, S.A.values
    fit = lambda yy, AA: minimize_scalar(lambda t: ((yy - t * (1 - np.exp(-AA))) ** 2).sum(), bounds=(-2, 3), method="bounded").x
    th = fit(y, A)
    loo_tool, loo_const = [], []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        loo_tool.append(y[i] - fit(y[m], A[m]) * (1 - np.exp(-A[i]))); loo_const.append(y[i] - y[m].mean())
    val.append(dict(outcome=ycol, theta=th, rmse_loo_tool=np.sqrt(np.mean(np.square(loo_tool))),
                    rmse_loo_const=np.sqrt(np.mean(np.square(loo_const))), corr_A_R=np.corrcoef(A, y)[0, 1]))
    print(val[-1])
pd.DataFrame(val).to_csv(OUT / "c06_tool_validation.csv", index=False)
print(S[["event", "state", "nearest", "n10", "A", "R020", "R040"]].round(2).sort_values("A").to_string(index=False))

# apply to open stores (2026 weekly revenue), theta from R040 fit; also show a range with theta from bands
theta = val[0]["theta"]
rev26 = W.loc[W.index >= "2026-01-05"].mean()
T = openst[openst.store_id.isin(rev26.dropna().index)].copy()
T[["A", "nearest_mi", "n_within_10mi"]] = [access(r.lat, r.lng, r.state, r.store_id) for r in T.itertuples()]
T["rev_wk_2026"] = T.store_id.map(rev26)
T["pred_recapture"] = theta * (1 - np.exp(-T.A))
T["annual_rev"] = T.rev_wk_2026 * 52
T["annual_lost_to_chain"] = T.annual_rev * (1 - T.pred_recapture)
T["lost_if_recapture_lo"] = T.annual_rev * (1 - 0.0); T["lost_if_recapture_hi"] = T.annual_rev * (1 - min(0.6, 2 * theta) * (1 - np.exp(-T.A)))
T = T.sort_values("pred_recapture")
cols = ["store_id", "city_clean", "state", "nearest_mi", "n_within_10mi", "A", "rev_wk_2026", "pred_recapture", "annual_rev", "annual_lost_to_chain"]
T[cols + ["lost_if_recapture_hi"]].to_csv(OUT / "c06_tool_open_stores.csv", index=False)
print(f"\ntheta={theta:.3f}; predicted recapture across open stores: {T.pred_recapture.describe().round(3).to_dict()}")
print("lowest recapture (isolated):\n", T[cols].head(6).round(2).to_string(index=False))
print("highest recapture (dense):\n", T[cols].tail(6).round(2).to_string(index=False))
# 'closure candidates' lens: smallest revenue AND highest recapture => least chain revenue lost per store closed
T["lost_share"] = 1 - T.pred_recapture
print("\nweakest 10% of stores by 2026 revenue: mean pred recapture", T[T.rev_wk_2026 <= T.rev_wk_2026.quantile(.1)].pred_recapture.mean().round(3))

# ---- threats ----
lines = []
comp = st[st.comp_set != "non-comp"]
E = ev[~ev.locator_live & ev.pre_rr.notna()]
lines.append(f"closed stores' pre-period revenue vs same-state comp mean (rr): median {E.pre_rr.median():.2f}, IQR {E.pre_rr.quantile(.25):.2f}-{E.pre_rr.quantile(.75):.2f} (comp mean = 1 by construction)")
# pre-trend of closing stores: rr in weeks -40..-27 vs -26..-13
P = pd.read_csv(OUT / "c02_closed_rr_paths.csv")
a = P[P.rel.between(-40, -27)].groupby("store_id").rr_over_base.mean(); b = P[P.rel.between(-26, -13)].groupby("store_id").rr_over_base.mean()
lines.append(f"closing stores' own trend (rr, wk -26..-13 / wk -40..-27): median {(b / a).median():.3f} over {(b / a).notna().sum()} stores")
nn_open = [access(r.lat, r.lng, r.state, r.store_id)[1] for r in comp.itertuples()]
nn_closed = [access(r.lat, r.lng, r.state, r.store_id)[1] for r in E.itertuples()]
lines.append(f"distance to nearest open store: closed median {np.median(nn_closed):.1f} mi vs comp stores median {np.median(nn_open):.1f} mi")
lines.append("closure month distribution: " + str(pd.to_datetime(E.close_week).dt.strftime('%b').value_counts().to_dict()))
N = pd.read_csv(OUT / "c03_neighbour_effects.csv")
lines.append(f"receivers within 20 mi: median pre-rev ${N[N.band != '20-40'].pre_rev.median():,.0f}/wk vs closed median ${E.pre_rev_wk.median():,.0f}/wk")
lines.append(f"events with an overlapping closure within 20 mi & 30 wks: {(E.overlap_closures_20mi_30wk.fillna('') != '').sum()} of {len(E)}")
open(OUT / "c06_threats.txt", "w").write("\n".join(lines)); print("\n".join(lines))
