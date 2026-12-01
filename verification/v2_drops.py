"""Store-level stops vs chain-wide stops, without the 25% rule.
A store 'confidently stopped' a product if it sold it in >=6 weeks, then had no sale for >=12 weeks to the end,
and the chance of that silence at its own past selling frequency is <1%.
Then ask: in the 12 weeks after that store stopped, did the rest of the chain keep selling it?"""
import pandas as pd, numpy as np, sys
D = sys.argv[1]
s = pd.read_parquet(f"{D}/sales_comp_slim.parquet"); ps = pd.read_parquet(f"{D}/pairs.parquet").reset_index()
st = pd.read_csv(f"{D}/comp_stores.csv")[["store_id","state"]]
NW = 88
ps["gap"] = NW - 1 - ps.l
ps["p0"] = (1 - ps.hit.clip(upper=.999)) ** ps.gap
elig = ps[ps.wks >= 6]
stop = elig[(elig.gap >= 12) & (elig.p0 < .01)].copy()
print(f"eligible pairs (>=6 selling weeks): {len(elig):,}; confident stops: {len(stop):,} ({len(stop)/len(elig):.1%})")
# chain units per product-week, and the stopping store's own units, to get 'rest of chain' before/after
cw = s.groupby(["product_id","w"]).units.sum().unstack(fill_value=0).reindex(columns=range(NW), fill_value=0)
cum = np.concatenate([np.zeros((len(cw),1)), cw.values.cumsum(1)], 1); idx = pd.Series(range(len(cw)), cw.index)
r = idx[stop.product_id].values; l = stop.l.values
pre = cum[r, l+1] - cum[r, np.maximum(l-11,0)]
post = cum[r, np.minimum(l+13,NW)] - cum[r, l+1]
own = s.merge(stop[["store_id","product_id","l"]], on=["store_id","product_id"])
own = own[own.w > own.l - 12].groupby(["store_id","product_id"]).units.sum()
stop["own_pre"] = own.reindex(pd.MultiIndex.from_frame(stop[["store_id","product_id"]])).fillna(0).values
stop["chain_ratio"] = post / np.maximum(pre - stop.own_pre.values, 1)
stop["kind"] = pd.cut(stop.chain_ratio, [-1, .2, .5, 1e9], labels=["chain-wide (rest of chain <20%)", "partial (20-50%)", "local (rest of chain >=50%)"])
stop = stop.merge(st, on="store_id")
print("\nKind of stop (count, share, share of the stopped items' revenue):")
k = stop.groupby("kind", observed=True).agg(n=("r","size"), rev=("r","sum"))
print(pd.concat([k.n, (k.n/k.n.sum()*100).round(1), (k.rev/k.rev.sum()*100).round(1)], axis=1, keys=["stops","%","% rev"]).to_string())
print("\nSize of stopped items (weekly units per store while active), by kind  p25/p50/p75/p90:")
for kk, g in stop.groupby("kind", observed=True): print(f"  {kk:34s}", g.rate.quantile([.25,.5,.75,.9]).round(2).tolist())
big = stop[stop.rate >= 1]
print(f"\nBig items only (>=1 unit/week in that store): {len(big):,} stops;", (big.kind.value_counts(normalize=True)*100).round(1).to_dict())
# state pattern of local stops: rate per eligible pair, and per store spread
e = elig.merge(st, on="store_id")
loc = stop[stop.kind.str.startswith("local")]
print("\nLocal stops by state (per 100 eligible pairs):", (loc.groupby("state").size()/e.groupby("state").size()*100).round(2).to_dict())
print("Chain-wide stops by state (per 100 eligible pairs):", (stop[stop.kind.str.startswith("chain")].groupby("state").size()/e.groupby("state").size()*100).round(2).to_dict())
per_store = (loc.groupby("store_id").size()/elig.groupby("store_id").size()*100).fillna(0)
print("Local stops per 100 eligible pairs, by store p10/50/90/max:", per_store.quantile([.1,.5,.9,1]).round(2).tolist())
print("Top 5 stores:", per_store.sort_values().tail(5).round(1).to_dict())
stop.to_parquet(f"{D}/stops.parquet")
