"""Idea check 4: the 2026 decline -- is it product/category-driven (same everywhere) or store-driven?
Also: is it fewer products sold, fewer units per product, or lower prices? And is promo intensity lower in 2026?"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"; OUT = Path(__file__).resolve().parent / "output"
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units", "revenue_usd"])
pr = pd.read_csv(D / "products_comp.csv", usecols=["product_id", "segment", "cat_L1", "brand"])
s["yr"] = np.select([(s.week_start >= "2025-02-03") & (s.week_start <= "2025-10-06"), (s.week_start >= "2026-02-02") & (s.week_start <= "2026-10-05")], [2025, 2026], 0)
s = s[s.yr > 0].merge(pr, on="product_id")
# chain-level: decompose revenue change into # product-store-weeks, units per psw, price
a = s.groupby("yr").agg(rev=("revenue_usd", "sum"), units=("units", "sum"), psw=("units", "size"), prods=("product_id", "nunique"))
a["upsw"] = a.units / a.psw; a["price"] = a.rev / a.units
print(a.round(3)); print("log changes:", np.log(a.loc[2026] / a.loc[2025]).round(3).to_dict())
# same-product decline (products sold in both years)
pp = s.groupby(["product_id", "yr"]).revenue_usd.sum().unstack().fillna(0)
both = pp[(pp[2025] > 0) & (pp[2026] > 0)]
print("revenue share from products sold both years:", round(both[2025].sum() / pp[2025].sum(), 3), round(both[2026].sum() / pp[2026].sum(), 3),
      " same-product log change:", round(np.log(both[2026].sum() / both[2025].sum()), 3))
# segment YoY
sg = s.groupby(["segment", "yr"]).revenue_usd.sum().unstack(); sg["yoy"] = np.log(sg[2026] / sg[2025]); sg["sh25"] = sg[2025] / sg[2025].sum()
print(sg.sort_values(2025, ascending=False).head(15)[["sh25", "yoy"]].round(3).to_string())
# store x segment: variance decomposition of log YoY into store and segment effects (weighted by 2025 revenue)
ss = s.groupby(["store_id", "segment", "yr"]).revenue_usd.sum().unstack().dropna()
ss = ss[(ss[2025] > 2000) & (ss[2026] > 0)].reset_index()
ss["y"] = np.log(ss[2026] / ss[2025]); w = ss[2025]
import statsmodels.formula.api as smf
top = sg.sort_values(2025, ascending=False).head(30).index; ss = ss[ss.segment.isin(top)]
for f in ["C(segment)", "C(store_id)", "C(segment) + C(store_id)"]:
    print("store x segment YoY  R2", round(smf.wls("y ~ " + f, ss, weights=ss[2025]).fit().rsquared, 3), "|", f)
# store-level: mix-predicted vs actual YoY
segyoy = sg.yoy
st = s.groupby(["store_id", "segment", "yr"]).revenue_usd.sum().unstack().fillna(0).reset_index()
st["pred26"] = st[2025] * np.exp(st.segment.map(segyoy).fillna(0))
g = st.groupby("store_id")[[2025, 2026, "pred26"]].sum()
g["act"] = np.log(g[2026] / g[2025]); g["mix"] = np.log(g.pred26 / g[2025])
print("store YoY sd actual", round(g.act.std(), 3), " sd mix-predicted", round(g.mix.std(), 3), " corr", round(g[["act", "mix"]].corr().iloc[0, 1], 3),
      " R2 of mix-only", round(g[["act", "mix"]].corr().iloc[0, 1] ** 2, 3))
g.to_csv(OUT / "i4_store_yoy.csv")
# own brand vs national
s["own"] = s.brand.str.contains("Office Depot|OfficeMax|TUL|Realspace|Foray|Ativa|WorkPro|Brenton", case=False, na=False)
ob = s.groupby(["own", "yr"]).revenue_usd.sum().unstack(); print("own-brand YoY:", np.log(ob[2026] / ob[2025]).round(3).to_dict())
# weekly chain revenue index for the timeline
wk = s.groupby(["yr", "week_start"]).revenue_usd.sum().reset_index(); wk.to_csv(OUT / "i4_weekly.csv", index=False)
