"""Independent check of Yang's setup, from the raw parquet (not her tables).
Builds comp stores (in feed by 2025-01-28, sells every week 2025-02-03..2026-10-05) and a slim sales file."""
import pandas as pd, numpy as np, sys
RAW = sys.argv[1]; OUT = sys.argv[2]
W0, W1 = pd.Timestamp("2025-02-03"), pd.Timestamp("2026-10-05")
s = pd.read_parquet(f"{RAW}/sales_weekly", columns=["week_start","store_id","product_id","units","revenue_usd"])
s["week_start"] = pd.to_datetime(s.week_start)
s = s[s.week_start.between(W0, W1)]
st = pd.read_parquet(f"{RAW}/stores")
wk = s.groupby("store_id").week_start.nunique()
nweeks = s.week_start.nunique()
comp = st[(pd.to_datetime(st.first_date) <= "2025-01-28") & st.store_id.map(wk).eq(nweeks)]
print("weeks", nweeks, "comp stores", len(comp), comp.state.value_counts().to_dict())
s = s[s.store_id.isin(comp.store_id)].copy()
s["w"] = ((s.week_start - W0).dt.days // 7).astype("int16")
for c in ["store_id","product_id"]: s[c] = s[c].astype("int32")
s["units"] = s.units.astype("int32")
s.drop(columns="week_start").to_parquet(f"{OUT}/sales_comp_slim.parquet", index=False)
comp.to_csv(f"{OUT}/comp_stores.csv", index=False)
print("rows", len(s), "units share of all-store window units: computed separately")
