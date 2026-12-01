"""Part 1, honest version: forecast only FUTURE sales, never weeks the forecaster has already seen.
  at launch  -> units in weeks 1-26 (and 1-52)
  after 4 wk -> units in weeks 5-26 (and 5-52)
  after 8 wk -> units in weeks 9-26 (and 9-52)
Week 1 = the launch week (Yang's effective entry week); any test-store sales before it count as 'already seen'.
Baselines: analog (median of similar past launches) and run-rate (keep selling at the observed weekly pace).
Time split: train on earlier launches, test on later ones."""
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
D = "analysis/data"; W0 = pd.Timestamp("2025-02-03"); NW = 88
t = pd.read_csv(f"{D}/eda/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week"])
p = pd.read_csv(f"{D}/products_comp.csv", encoding="utf-8-sig", usecols=["product_id","title","median_price_usd","cat_L1"])
L = t[t.intro_type.isin(["new","replacement"])].merge(p, on="product_id")
L = L[~L.title.str.contains("open box", case=False)].copy()
L["F"] = (L.eff_first_week - W0).dt.days // 7
s = pd.read_parquet(f"{D}/sales_weekly_comp.parquet", columns=["week_start","store_id","product_id","units"])
s = s[s.product_id.isin(L.product_id)].copy(); s["w"] = (s.week_start - W0).dt.days // 7
U = s.groupby(["product_id","w"]).units.sum().unstack(fill_value=0).reindex(columns=range(NW), fill_value=0)
S = s.groupby(["product_id","w"]).store_id.nunique().unstack(fill_value=0).reindex(columns=range(NW), fill_value=0)
C = np.concatenate([np.zeros((len(U),1)), U.values.cumsum(1)], 1); row = pd.Series(range(len(U)), U.index)
L = L[L.product_id.isin(U.index)].set_index("product_id")
r = row[L.index].values; F = L.F.values
def units(a, b):     # units in launch weeks a..b (week 1 = launch week); NaN if not fully observed
    hi = F + b - 1
    out = C[r, np.clip(hi + 1, 0, NW)] - C[r, np.clip(F + a - 1, 0, NW)]
    return np.where(hi <= NW - 1, out, np.nan)
pre_launch = C[r, np.clip(F, 0, NW)]                         # all sales before the launch week
L["seen4"] = units(1, 4) + pre_launch; L["seen8"] = units(1, 8) + pre_launch
L["last4"] = units(1, 4); L["last4b"] = units(5, 8)          # pace measures
L["stores4"] = [S.iloc[i, f:f+4].max() for i, f in zip(r, F)]
L["stores8"] = [S.iloc[i, f:min(f+8, NW)].max() for i, f in zip(r, F)]
tgt = {"wk1-26": (1, 26), "wk5-26": (5, 26), "wk9-26": (9, 26), "wk1-52": (1, 52), "wk5-52": (5, 52), "wk9-52": (9, 52)}
for k, (a, b) in tgt.items(): L[k] = units(a, b)
L["log_price"] = np.log(L.median_price_usd.clip(lower=.1))
L["sub_price_rel"] = L.log_price - L.groupby("subsegment").log_price.transform("median")
L["own_brand"] = (L.brand == "Office Depot").astype(int); L["is_repl"] = (L.intro_type == "replacement").astype(int)
L["reset"] = L.intro_in_reset_week.astype(int); L["month"] = L.eff_first_week.dt.month
for c in ["segment","cat_L1","subsegment","brand"]: L[c + "_c"] = L[c].astype("category").cat.codes
base = ["log_price","sub_price_rel","own_brand","is_repl","reset","month","segment_c","cat_L1_c","subsegment_c","brand_c"]
L["l_seen4"] = np.log1p(L.seen4); L["l_seen8"] = np.log1p(L.seen8)
L["l_wk1_4"] = np.log1p(L.last4); L["l_wk5_8"] = np.log1p(L.last4b)

def score(y_log, pred_log):
    r2 = 1 - ((y_log - pred_log) ** 2).sum() / ((y_log - y_log.mean()) ** 2).sum()
    yu, pu = np.expm1(y_log), np.expm1(pred_log)
    r2u = 1 - ((yu - pu) ** 2).sum() / ((yu - yu.mean()) ** 2).sum()
    return {"R2 log": round(r2, 2), "R2 units": round(r2u, 2), "WAPE": f"{np.abs(pu - yu).sum() / yu.sum():.0%}",
            "within 2x": f"{(np.abs(pred_log - y_log) <= np.log(2)).mean():.0%}"}

def run(target, info, cut):
    a, b = tgt[target]
    d = L[L[target].notna() & (L[target] > 0)].copy(); d["y"] = np.log1p(d[target])
    tr, te = d[d.F <= cut].copy(), d[d.F > cut].copy()
    a_sub = tr.groupby("subsegment").y.median(); a_seg = tr.groupby("segment").y.median()
    te["analog"] = te.subsegment.map(a_sub).fillna(te.segment.map(a_seg)).fillna(tr.y.median())
    loo = tr.groupby("subsegment").y.transform(lambda v: (v.sum() - v) / (len(v) - 1) if len(v) > 1 else np.nan)
    tr["analog"] = loo.fillna(tr.segment.map(a_seg)).fillna(tr.y.median())
    out = {"analog baseline": score(te.y, te.analog)}
    if info == 0:
        feats = base + ["analog"]
    else:
        k = info; n_future = b - a + 1
        pace = te.last4 / 4 if k == 4 else te.last4b / 4        # most recent 4-week pace
        out["run-rate baseline"] = score(te.y, np.log1p(pace * n_future))
        feats = base + ["analog", f"l_seen{k}", "l_wk1_4", f"stores{k}"] + (["l_wk5_8"] if k == 8 else [])
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, min_samples_leaf=20, random_state=0)
    m.fit(tr[feats], tr.y); out["model"] = score(te.y, m.predict(te[feats]))
    print(f"\n{target} forecast {'at launch' if info == 0 else f'after {info} weeks'}: train {len(tr)} (launch <= week {cut}), test {len(te)}")
    print(pd.DataFrame(out).T.to_string())
run("wk1-26", 0, 40); run("wk5-26", 4, 40); run("wk9-26", 8, 40)
run("wk1-52", 0, 20); run("wk5-52", 4, 20); run("wk9-52", 8, 20)
