"""Part 1 feasibility: how well can we forecast a new product's chain sales at 13 / 26 / 52 weeks after launch,
(a) at launch from attributes + analogs, (b) after 4 weeks, (c) after 8 weeks? Time split: train on earlier launches."""
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
D = "analysis/data"; W0 = pd.Timestamp("2025-02-03"); NW = 88
t = pd.read_csv(f"{D}/eda/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week"])
p = pd.read_csv(f"{D}/products_comp.csv", encoding="utf-8-sig", usecols=["product_id","title","median_price_usd","cat_L1"])
L = t[t.intro_type.isin(["new","replacement"])].merge(p, on="product_id")
L = L[~L.title.str.contains("open box", case=False)].copy()
L["F"] = (L.eff_first_week - W0).dt.days // 7
s = pd.read_parquet(f"{D}/sales_weekly_comp.parquet", columns=["week_start","store_id","product_id","units"])
s = s[s.product_id.isin(L.product_id)]; s["w"] = (s.week_start - W0).dt.days // 7
U = s.groupby(["product_id","w"]).units.sum().unstack(fill_value=0).reindex(columns=range(NW), fill_value=0)
S = s.groupby(["product_id","w"]).store_id.nunique().unstack(fill_value=0).reindex(columns=range(NW), fill_value=0)
C = U.cumsum(1)
L = L[L.product_id.isin(U.index)].set_index("product_id")
def cum(pid, k):           # units from first sale through launch week + k - 1
    e = L.at[pid, "F"] + k - 1
    return C.at[pid, e] if e <= NW - 1 else np.nan
for k in [4, 8, 13, 26, 52]: L[f"cum{k}"] = [cum(i, k) for i in L.index]
L["stores4"] = [S.loc[i, L.at[i,"F"]:L.at[i,"F"]+3].max() for i in L.index]
L["stores8"] = [S.loc[i, L.at[i,"F"]:min(L.at[i,"F"]+7, NW-1)].max() for i in L.index]
print("launches (new + replacement, excl open box):", len(L))
print("with complete history:", {k: int(L[f"cum{k}"].notna().sum()) for k in [4,8,13,26,52]})
print("units in first 26 weeks p10/50/90:", L.cum26.quantile([.1,.5,.9]).round(0).tolist())
print("share of 26-week units already sold by week 4: median %.0f%%, by week 8: %.0f%%" %
      (100*(L.cum4/L.cum26).median(), 100*(L.cum8/L.cum26).median()))
# features
L["log_price"] = np.log(L.median_price_usd.clip(lower=.1))
L["sub_price_rel"] = L.log_price - L.groupby("subsegment").log_price.transform("median")
L["own_brand"] = (L.brand == "Office Depot").astype(int)
L["is_repl"] = (L.intro_type == "replacement").astype(int)
L["reset"] = L.intro_in_reset_week.astype(int)
L["month"] = L.eff_first_week.dt.month
for c in ["segment","cat_L1","subsegment","brand"]: L[c+"_c"] = L[c].astype("category").cat.codes
base = ["log_price","sub_price_rel","own_brand","is_repl","reset","month","segment_c","cat_L1_c","subsegment_c","brand_c"]
def run(target, cut_week):
    d = L[L[target].notna() & (L[target] > 0)].copy(); d["y"] = np.log1p(d[target])
    tr, te = d[d.F <= cut_week], d[d.F > cut_week]
    # analog: median outcome of earlier (training) launches in the same subsegment, else segment, else overall
    a_sub = tr.groupby("subsegment").y.median(); a_seg = tr.groupby("segment").y.median()
    for x in (tr, te):
        x["analog"] = x.subsegment.map(a_sub).fillna(x.segment.map(a_seg)).fillna(tr.y.median())
    tr = tr.copy(); tr["analog"] = tr.subsegment.map(tr.groupby("subsegment").y.transform(lambda v: (v.sum()-v)/(len(v)-1) if len(v) > 1 else np.nan)).fillna(tr.analog)
    out = {}
    sets = {"analog only (baseline)": None, "at launch": base + ["analog"],
            "after 4 weeks": base + ["analog","l4","stores4"], "after 8 weeks": base + ["analog","l8","stores8"]}
    for x in (tr, te): x["l4"] = np.log1p(x.cum4); x["l8"] = np.log1p(x.cum8)
    for name, f in sets.items():
        if f is None: pred = te.analog.values
        else:
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, min_samples_leaf=20, random_state=0)
            m.fit(tr[f], tr.y); pred = m.predict(te[f])
        err = np.expm1(pred) - np.expm1(te.y)
        r2 = 1 - ((te.y - pred)**2).sum() / ((te.y - te.y.mean())**2).sum()
        within2x = (np.abs(pred - te.y) <= np.log(2)).mean()
        out[name] = {"R2 (log)": round(r2, 2), "WAPE": f"{np.abs(err).sum()/np.expm1(te.y).sum():.0%}", "within 2x": f"{within2x:.0%}"}
    print(f"\nTARGET {target}: train {len(tr)} launches (to week {cut_week}), test {len(te)}")
    print(pd.DataFrame(out).T.to_string())
run("cum13", 50); run("cum26", 40); run("cum52", 20)
