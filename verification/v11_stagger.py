"""Part 2: is the staggered rollout real (late stores get the product later) or detection (late stores just sell
slower, so their first sale comes later)? And during the stagger, do early-store vs late-store sales differ?
Out-of-sample: rank stores early/late using ODD product ids, test on EVEN product ids (and vice versa)."""
import pandas as pd, numpy as np
D = "analysis/data"; W0 = pd.Timestamp("2025-02-03"); NW = 88
t = pd.read_csv(f"{D}/eda/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week"])
L = t[t.intro_type.isin(["new","replacement"])][["product_id","subsegment","eff_first_week"]].copy()
L["F"] = (L.eff_first_week - W0).dt.days // 7
s = pd.read_parquet(f"{D}/sales_weekly_comp.parquet", columns=["week_start","store_id","product_id","units","revenue_usd"])
s["w"] = ((s.week_start - W0).dt.days // 7).astype(int)
stores = np.sort(s.store_id.unique())
# store lateness score from one half of products: first-sale week minus launch week, adjusted for the store's sales speed
x = s[s.product_id.isin(L.product_id)].merge(L[["product_id","F"]], on="product_id")
fs = x.groupby(["product_id","store_id"]).agg(S=("w","min"), F=("F","first")).reset_index()
post = x[(x.w >= x.F) & (x.w < x.F + 26)].groupby(["product_id","store_id"]).units.sum().rename("u26")
fs = fs.join(post, on=["product_id","store_id"]).fillna({"u26": 0})
fs["lag"] = (fs.S - fs.F).clip(-8, 26)
fs["rb"] = pd.qcut(np.log1p(fs.u26).rank(method="first"), 5, labels=False)
fs["res"] = fs.lag - fs.groupby(["product_id","rb"]).lag.transform("median")
def groups(half):
    sc = fs[fs.product_id % 2 == half].groupby("store_id").res.mean()
    return pd.qcut(sc.rank(method="first"), 3, labels=["early","middle","late"])
size = s.groupby("store_id").revenue_usd.sum()
g_odd = groups(1)
print("store groups from odd products; avg store revenue by group (index, middle=100):",
      (size.groupby(g_odd).mean() / size.groupby(g_odd).mean()["middle"] * 100).round(0).to_dict())

# TEST 1 (arrival curve) on even products: share of stores in each group selling the product in each week around launch,
# for FAST products only (sold in most stores most weeks once established) so 'no sale' really means 'not there yet'.
ev = L[L.product_id % 2 == 0]
wk = x[x.product_id.isin(ev.product_id)].groupby(["product_id","w"]).store_id.nunique().unstack(fill_value=0)
steady = wk.apply(lambda r: r.loc[L.set_index("product_id").at[r.name,"F"]+8: L.set_index("product_id").at[r.name,"F"]+20].mean() if r.name in L.product_id.values else np.nan, axis=1)
fast = steady[steady >= 0.3 * len(stores)].index
print(f"\nfast even-id launches (selling in >=30% of stores per week once established): {len(fast)}")
xx = x[x.product_id.isin(fast)].copy(); xx["rel"] = xx.w - xx.F; xx["grp"] = xx.store_id.map(g_odd)
cur = {}
for grp in ["early","middle","late"]:
    n = (g_odd == grp).sum()
    c = xx[(xx.grp == grp) & xx.rel.between(-2, 16)].groupby("rel").apply(lambda d: d[["product_id","store_id"]].drop_duplicates().shape[0]) / (len(fast) * n)
    cur[grp] = (c * 100).round(0)
cur = pd.DataFrame(cur).T
print("% of stores selling the product that week, by group (weeks relative to launch):")
print(cur.loc[:, [-2,-1,0,1,2,3,4,6,8,12,16]].to_string())
# weeks for each group to reach 80% of its own week 12-16 level
for grp in cur.index:
    plateau = cur.loc[grp, 12:16].mean(); hit = cur.loc[grp][cur.loc[grp] >= .8 * plateau]
    print(f"  {grp:7s}: plateau {plateau:.0f}% of stores, reaches 80% of plateau at week {hit.index.min()}")

print("same curve as % of each group's own plateau (weeks 8-16):")
print((cur.div(cur.loc[:, 8:16].mean(1), axis=0) * 100).round(0).loc[:, [-1,0,1,2,3,4]].to_string())

# TEST 2: during weeks 0-1 (the only stagger window), do early stores differ from late stores?
# Event = all new/replacement launches in one subsegment in one launch week. Per store: subsegment revenue split into
# the launched products vs everything else, weeks 0-1 vs weeks -8..-1 (per week), as % of the store's pre level.
# Placebo = same events moved 13 weeks earlier.
sub = pd.read_csv(f"{D}/products_comp.csv", encoding="utf-8-sig", usecols=["product_id","subsegment"])
ss = s.merge(sub, on="product_id")
si = {v: i for i, v in enumerate(stores)}
kk = {v: i for i, v in enumerate(ss.subsegment.unique())}
SUB = np.zeros((len(kk), len(stores), NW)); np.add.at(SUB, (ss.subsegment.map(kk).values, ss.store_id.map(si).values, ss.w.values), ss.revenue_usd.values)
evL = L[L.product_id % 2 == 0]
pp = ss[ss.product_id.isin(evL.product_id)]
kp = {v: i for i, v in enumerate(pp.product_id.unique())}
PR = np.zeros((len(kp), len(stores), NW)); np.add.at(PR, (pp.product_id.map(kp).values, pp.store_id.map(si).values, pp.w.values), pp.revenue_usd.values)
grp = np.array([str(g_odd.get(v, "nan")) for v in stores])
def test(shift):
    rows = []
    for (sb, F), e in evL.groupby(["subsegment","F"]):
        F = F - shift
        if F - 8 < 0 or F + 1 > NW - 1 or sb not in kk: continue
        tot = SUB[kk[sb]]; nwr = sum(PR[kp[q]] for q in e.product_id if q in kp)
        if np.isscalar(nwr): continue
        pre = tot[:, F-8:F].sum(1) / 8
        inc = (tot[:, F:F+2] - nwr[:, F:F+2]).sum(1) / 2; nw = nwr[:, F:F+2].sum(1) / 2
        ok = pre > 0
        r = pd.DataFrame({"grp": grp[ok], "inc_chg": inc[ok] / pre[ok] - 1, "new_share": nw[ok] / pre[ok]})
        rows.append(r.groupby("grp")[["inc_chg","new_share"]].mean().assign(event=f"{sb}|{F}"))
    z = pd.concat(rows).reset_index()
    w = z.pivot(index="event", columns="grp", values=["inc_chg","new_share"]).dropna()
    dif_inc = w["inc_chg"]["early"] - w["inc_chg"]["late"]; dif_new = w["new_share"]["early"] - w["new_share"]["late"]
    se = lambda v: v.std() / np.sqrt(len(v))
    return len(w), dif_new.mean(), se(dif_new), dif_inc.mean(), se(dif_inc)
for name, sh in [("ACTUAL weeks 0-1", 0), ("PLACEBO 13 weeks earlier", 13)]:
    n, a, sa, b, sb_ = test(sh)
    print(f"{name}: events {n}; early minus late stores, as % of pre-launch subsegment revenue: "
          f"new products {a*100:+.1f} pts (se {sa*100:.1f}); other subsegment products {b*100:+.1f} pts (se {sb_*100:.1f})")
