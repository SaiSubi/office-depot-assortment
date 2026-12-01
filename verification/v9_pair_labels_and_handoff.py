"""Hand labels for the 60 sampled best-match pairs (read by Claude on 2026-11-24), weighted to all non-QuickStudy
best matches; plus a store-overlap check: across stores, does the old product's pre-exit sales level predict the new
product's post-entry sales level? Real successors should be sold to the same store customers."""
import pandas as pd, numpy as np
m = pd.read_csv("verification/output/replacement_pairs_yang_rule.csv", parse_dates=["eff_first_week_new","eff_last_week_old"])
ids = pd.read_csv("verification/output/_sample_ids.csv")
# Y = direct successor (same line / function, new version or design), P = rotation or close substitute, N = not a replacement
lab = list("NNNNNNPNNNNPNPP" "YNPPNYPPPNPPPPP" "PPNYYNPNYYYPPPP" "YYPYYPYYYPYYPYN")
ids["label"] = lab
nd = m[~m.dated]
best = nd[nd.best_for_new].sort_values("sim_seq", ascending=False).drop_duplicates("product_id_new")
bands = [0, .45, .6, .75, 1.01]
x = best[best.brand != "QuickStudy"].copy(); x["band"] = pd.cut(x.sim_seq, bands)
ids["band"] = pd.cut(ids.sim_seq, bands)
tab = pd.crosstab(ids.band, ids.label)
w = x.band.value_counts().sort_index()
share = tab.div(tab.sum(1), axis=0)
print("labels in sample by similarity band:\n", tab.to_string())
print("\nbest matches per band (all 753 non-QuickStudy):", w.to_dict())
est = (share.mul(w, axis=0)).sum()
print("estimated counts over 753 best matches:", est.round(0).to_dict(), "| shares:", (est / est.sum() * 100).round(0).to_dict())

# store overlap: units of old in its last 26 weeks vs units of new in its first 26 weeks, by store
s = pd.read_parquet("analysis/data/sales_weekly_comp.parquet", columns=["week_start","store_id","product_id","units"])
pairs = x[["product_id_old","product_id_new","eff_last_week_old","eff_first_week_new","sim_seq","band"]].merge(ids[["product_id_old","product_id_new","label"]], how="left")
old = s.merge(pairs[["product_id_old","eff_last_week_old"]].drop_duplicates(), left_on="product_id", right_on="product_id_old")
old = old[(old.week_start > old.eff_last_week_old - pd.Timedelta(weeks=26)) & (old.week_start <= old.eff_last_week_old)]
old = old.groupby(["product_id_old","store_id"]).units.sum().rename("u_old")
new = s.merge(pairs[["product_id_new","eff_first_week_new"]].drop_duplicates(), left_on="product_id", right_on="product_id_new")
new = new[(new.week_start >= new.eff_first_week_new) & (new.week_start < new.eff_first_week_new + pd.Timedelta(weeks=26))]
new = new.groupby(["product_id_new","store_id"]).units.sum().rename("u_new")
stores = s.store_id.unique()
def corr(r):
    a = old.loc[r.product_id_old].reindex(stores, fill_value=0) if r.product_id_old in old.index.get_level_values(0) else pd.Series(0, index=stores)
    b = new.loc[r.product_id_new].reindex(stores, fill_value=0) if r.product_id_new in new.index.get_level_values(0) else pd.Series(0, index=stores)
    return np.corrcoef(np.log1p(a), np.log1p(b))[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
pairs["store_corr"] = pairs.apply(corr, axis=1)
# baseline: random same-subsegment-free pairing (shuffle new products)
rng = np.random.default_rng(0); sh = pairs.copy(); sh["product_id_new"] = rng.permutation(sh.product_id_new.values)
sh["store_corr"] = sh.apply(corr, axis=1)
print("\nstore-overlap correlation (log units across 227 stores), median:")
print("  by hand label:", pairs.dropna(subset=["label"]).groupby("label").store_corr.median().round(2).to_dict())
print("  by similarity band:", pairs.groupby("band", observed=True).store_corr.median().round(2).to_dict())
print("  random pairing baseline:", round(sh.store_corr.median(), 2))
pairs.to_csv("verification/output/replacement_best_matches_scored.csv", index=False)
