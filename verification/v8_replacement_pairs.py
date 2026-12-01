"""Rebuild Yang's replacement pairs as an explicit table and score how alike the two titles are.
Yang's rule (scripts/07_product_typology.py): introduced product + exiting product with the same brand and subsegment,
entry within 8 weeks of the exit (either side), median price ratio new/old in 0.67-1.5x."""
import pandas as pd, numpy as np, re
from difflib import SequenceMatcher
D = "analysis/data"
t = pd.read_csv(f"{D}/eda/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week","eff_last_week"])
p = pd.read_csv(f"{D}/products_comp.csv", encoding="utf-8-sig", usecols=["product_id","title","median_price_usd","revenue_usd","title_year"])
t = t.merge(p, on="product_id")
r = t[t.in_reach]
ent = r[r.lifecycle_eff.str.startswith("entered")]
ex = r[r.lifecycle_eff.str.endswith("exited")]
k = ["brand","subsegment"]
cols = ["product_id","title","eff_first_week","eff_last_week","median_price_usd","revenue_usd","title_year","intro_type","exit_type"]
m = ent[k+cols].merge(ex[k+cols], on=k, suffixes=("_new","_old"))
m["gap_wk"] = (m.eff_first_week_new - m.eff_last_week_old).dt.days // 7       # + = new arrives after old exits
m["price_ratio"] = m.median_price_usd_new / m.median_price_usd_old
m = m[(m.product_id_new != m.product_id_old) & m.gap_wk.abs().le(8) & m.price_ratio.between(2/3, 3/2)].copy()

def norm(s):
    s = re.sub(r"\b(19|20)\d\d\b", " ", str(s).lower())          # drop years so 2025 vs 2026 planners compare on the rest
    return re.sub(r"[^a-z0-9]+", " ", s).strip()
def tokens(s): return set(norm(s).split())
m["sim_seq"] = [SequenceMatcher(None, norm(a), norm(b)).ratio() for a, b in zip(m.title_new, m.title_old)]
m["sim_jac"] = [len(tokens(a) & tokens(b)) / max(len(tokens(a) | tokens(b)), 1) for a, b in zip(m.title_new, m.title_old)]
m["dated"] = m.title_year_new.notna() | m.title_year_old.notna()
m["cands_for_new"] = m.groupby("product_id_new").product_id_old.transform("size")
m["cands_for_old"] = m.groupby("product_id_old").product_id_new.transform("size")
m["best_for_new"] = m.sim_seq.eq(m.groupby("product_id_new").sim_seq.transform("max"))
m["best_for_old"] = m.sim_seq.eq(m.groupby("product_id_old").sim_seq.transform("max"))
m.to_csv("verification/output/replacement_pairs_yang_rule.csv", index=False)

print(f"pairs under Yang's rule: {len(m):,}  (dated {m.dated.sum():,}, non-dated {(~m.dated).sum():,})")
print(f"distinct new products {m.product_id_new.nunique():,}, distinct old products {m.product_id_old.nunique():,}")
nd = m[~m.dated]
print("non-dated: candidates per new product  ", nd.groupby("product_id_new").size().value_counts().sort_index().head(8).to_dict())
print("non-dated: candidates per old product  ", nd.groupby("product_id_old").size().value_counts().sort_index().head(8).to_dict())
print("non-dated title similarity (seq) p10/25/50/75/90:", nd.sim_seq.quantile([.1,.25,.5,.75,.9]).round(2).tolist())
print("non-dated pairs by similarity band:", pd.cut(nd.sim_seq, [0,.4,.6,.8,1.01]).value_counts().sort_index().to_dict())
print("non-dated top brands:", nd.brand.value_counts().head(8).to_dict())
print("non-dated top subsegments:", nd.subsegment.str.split(" > ").str[-1].value_counts().head(8).to_dict())
