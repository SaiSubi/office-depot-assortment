"""Idea check 5: razor/blade -- do stores that sell more printers of brand B sell more B ink later?
Cross-store, brand-level, controlling for store size (non-printing revenue)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units", "revenue_usd"])
pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "brand", "segment", "subsegment", "title"])
s = s.merge(pr, on="product_id")
s["kind"] = np.select([s.segment.eq("Computers & Accessories > Ink & Toner"), s.segment.eq("Computers & Accessories > Printers")], ["ink", "printer"], "other")
s["half"] = np.where(s.week_start < "2025-10-06", "H1", "H2")   # first ~35 weeks vs rest
print("ink brands:", s[s.kind == "ink"].groupby("brand").revenue_usd.sum().sort_values(ascending=False).head(8).div(1e6).round(1).to_dict())
print("printer brands:", s[s.kind == "printer"].groupby("brand").units.sum().sort_values(ascending=False).head(8).to_dict())
print("printer subsegment units:", s[s.kind == "printer"].groupby("subsegment").units.sum().to_dict())
B = ["HP", "Canon", "Epson", "Brother"]
s["b"] = np.where(s.brand.isin(B), s.brand, "x")
other = s[s.kind == "other"].groupby("store_id").revenue_usd.sum().rename("other_rev")
pr_u = s[(s.kind == "printer") & (s.half == "H1")].groupby(["store_id", "b"]).units.sum().rename("printers_H1")
ink_r = s[(s.kind == "ink") & (s.half == "H2")].groupby(["store_id", "b"]).revenue_usd.sum().rename("ink_H2")
ink_r1 = s[(s.kind == "ink") & (s.half == "H1")].groupby(["store_id", "b"]).revenue_usd.sum().rename("ink_H1")
X = pd.concat([pr_u, ink_r, ink_r1], axis=1).reset_index().merge(other, on="store_id")
X = X[X.b != "x"].dropna()
for c in ["printers_H1", "ink_H2", "ink_H1", "other_rev"]: X["l_" + c] = np.log(X[c].clip(lower=1))
m = smf.ols("l_ink_H2 ~ l_printers_H1 + C(b) + C(b):l_other_rev", X).fit(); print("ink_H2 ~ printers_H1 (+brand, size):", round(m.params.l_printers_H1, 3), "se", round(m.bse.l_printers_H1, 3), "R2", round(m.rsquared, 3))
m = smf.ols("l_ink_H2 ~ l_printers_H1 + l_ink_H1 + C(b) + C(b):l_other_rev", X).fit(); print("  ... + ink_H1:", round(m.params.l_printers_H1, 3), "se", round(m.bse.l_printers_H1, 3))
# store FE: within-store across brands -- brand share of printers vs brand share of ink
X["store_ink"] = X.groupby("store_id").ink_H2.transform("sum"); X["store_pr"] = X.groupby("store_id").printers_H1.transform("sum")
X["ink_sh"] = X.ink_H2 / X.store_ink; X["pr_sh"] = X.printers_H1 / X.store_pr
X["ink_sh_dm"] = X.ink_sh - X.groupby("b").ink_sh.transform("mean"); X["pr_sh_dm"] = X.pr_sh - X.groupby("b").pr_sh.transform("mean")
print("corr(brand share of store printers H1, brand share of store ink H2), demeaned by brand:", round(X[["ink_sh_dm", "pr_sh_dm"]].corr().iloc[0, 1], 3))
for b in B:
    g = X[X.b == b]; print(f"  {b:8s} corr(log printers/other, log ink/other):", round(np.corrcoef(g.l_printers_H1 - g.l_other_rev, g.l_ink_H2 - g.l_other_rev)[0, 1], 3), " n", len(g))
# supertank share and cartridge ink
st = s[(s.kind == "printer") & (s.half == "H1")].groupby("store_id").apply(lambda x: x[x.subsegment.str.contains("Supertank")].units.sum() / x.units.sum()).rename("supertank_sh")
ink_tot = s[(s.kind == "ink") & (s.half == "H2")].groupby("store_id").revenue_usd.sum()
Y = pd.concat([st, ink_tot.rename("ink"), other], axis=1).dropna(); Y["lr"] = np.log(Y.ink / Y.other_rev)
print("corr(supertank share of printers, ink/other revenue):", round(Y[["supertank_sh", "lr"]].corr().iloc[0, 1], 3))
print("store-level ink revenue share of total: p10/p50/p90", (Y.ink / (Y.ink + Y.other_rev)).quantile([.1, .5, .9]).round(3).tolist())
# weekly chain: printers lead ink?
w = s[s.kind != "other"].groupby(["week_start", "kind"]).units.sum().unstack()
w = np.log(w).diff(52).dropna()
print("YoY-differenced weekly chain: corr(ink_t, printers_{t-k}) for k=0,4,8,13:", [round(w.ink.corr(w.printer.shift(k)), 2) for k in [0, 4, 8, 13]], "n=", len(w))
