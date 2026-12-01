"""Compare intro / exit typology at 10%, 25% (Yang's choice) and 50% effective-share thresholds."""
import pandas as pd, sys
SC = sys.argv[1]
T = {k: pd.read_csv(f"{SC}/t{k}/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week","eff_last_week"])
     for k in ["0.10", "0.25", "0.50"]}
base = pd.read_csv("analysis/data/eda/product_types_comp.csv", encoding="utf-8-sig")
assert T["0.25"].set_index("product_id")[["intro_type","exit_type"]].equals(base.set_index("product_id")[["intro_type","exit_type"]]), "25% run does not reproduce Yang's file"
print("25% run reproduces Yang's file exactly.\n")
rows = {}
for k, t in T.items():
    r = t[t.in_reach]
    I = r[~r.intro_type.isin(["below reach", "no intro (on shelf at start)"])]
    E = r[~r.exit_type.isin(["below reach", "no exit (active at end)"])]
    nd = E[E.exit_type != "dated / planned"]
    new = I[I.intro_type == "new"]
    rows[k] = {"introductions": len(I), **{f"  {c}": (I.intro_type == c).sum() for c in ["new","replacement","dated / seasonal","limited rollout","recent (too early to judge)"]},
               "exits": len(E), **{f"  {c}": (E.exit_type == c).sum() for c in ["discontinued","replaced","clearance","dated / planned"]},
               "intros with a predecessor (flag)": I.has_predecessor.sum(), "exits with a successor (flag)": E.has_successor.sum(),
               "% non-dated exits replaced": round(100 * nd.has_successor.mean(), 1),
               "failed intros (entered and exited)": r.failed_intro.sum(),
               "new: median weeks to typical store": new.rollout_median_lag_wk.median(),
               "new: median life (weeks, effective)": new.life_weeks_eff.median()}
print(pd.DataFrame(rows).to_string())
# how many products change status between thresholds
a, b, c = (T[k].set_index("product_id") for k in ["0.10", "0.25", "0.50"])
for name, col in [("intro", "intro_type"), ("exit", "exit_type")]:
    print(f"\n{name} type agreement with 25%:  10% -> {(a[col] == b[col]).mean():.1%},  50% -> {(c[col] == b[col]).mean():.1%}")
d = (c.eff_last_week - a.eff_last_week).dt.days / 7
ex = b.exit_type.isin(["discontinued","replaced","clearance"])
print("exit week shift 10% -> 50% for non-dated exits (weeks) p25/50/75/90:", d[ex].quantile([.25,.5,.75,.9]).tolist())
d = (c.eff_first_week - a.eff_first_week).dt.days / 7
it = b.intro_type.isin(["new","replacement"])
print("intro week shift 10% -> 50% for new + replacement intros (weeks) p25/50/75/90:", d[it].quantile([.25,.5,.75,.9]).tolist())
