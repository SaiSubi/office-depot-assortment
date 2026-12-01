"""Placebo: cut the data at week 60 and re-run the stop test. Stops that sell again in weeks 60-87 are false stops.
Also: how synchronised chain-wide stops are across stores, and whether state matters for their timing."""
import pandas as pd, numpy as np, sys
D = sys.argv[1]; CUT = 60
s = pd.read_parquet(f"{D}/sales_comp_slim.parquet")
st = pd.read_csv(f"{D}/comp_stores.csv")[["store_id","state"]]
a = s[s.w < CUT]
ps = a.groupby(["store_id","product_id"]).agg(wks=("w","size"), u=("units","sum"), f=("w","min"), l=("w","max"))
ps["span"] = ps.l - ps.f + 1; ps["hit"] = ps.wks/ps.span; ps["rate"] = ps.u/ps.span
ps["gap"] = CUT - 1 - ps.l; ps["p0"] = (1-ps.hit.clip(upper=.999))**ps.gap
stop = ps[(ps.wks>=6)&(ps.gap>=12)&(ps.p0<.01)].reset_index()
later = s[s.w >= CUT].groupby(["store_id","product_id"]).units.sum()
stop["came_back"] = pd.MultiIndex.from_frame(stop[["store_id","product_id"]]).isin(later.index)
chain_later = s[s.w >= CUT].groupby("product_id").units.sum()
stop["product_alive_later"] = stop.product_id.map(chain_later).fillna(0) > 0
print(f"placebo stops (data cut at week {CUT}): {len(stop):,}")
print(f"  came back in that store later: {stop.came_back.mean():.1%}")
al = stop[stop.product_alive_later]
print(f"  among products still selling in the chain after the cut: came back {al.came_back.mean():.1%} (n={len(al):,})")
for lo,hi in [(0,.25),(.25,.5),(.5,1),(1,1e9)]:
    g = al[(al.rate>=lo)&(al.rate<hi)]; print(f"    item size {lo}-{hi} units/wk: came back {g.came_back.mean():.1%} (n={len(g):,})")
# synchronisation of chain-wide stops (full data)
full = pd.read_parquet(f"{D}/stops.parquet")
cwd = full[full.kind.astype(str).str.startswith("chain")]
g = cwd.groupby("product_id").l
sync = pd.DataFrame({"n": g.size(), "iqr": g.quantile(.75)-g.quantile(.25)})
sync = sync[sync.n >= 20]
print(f"\nchain-wide products with >=20 confident store stops: {len(sync):,}")
print("  spread of store stop weeks (IQR, weeks) p25/50/75/90:", sync.iqr.quantile([.25,.5,.75,.9]).tolist())
# state timing within product: stop week minus product median, averaged by state
c = cwd[cwd.product_id.isin(sync.index)].copy()
c["dev"] = c.l - c.groupby("product_id").l.transform("median")
print("  mean stop week vs product median, by state (weeks):", c.groupby("state").dev.mean().round(2).to_dict())
loc = full[full.kind.astype(str).str.startswith("local")]
print("\nlocal stops by quarter of last sale:", loc.groupby((loc.l//13)).size().to_dict(), "(13-week blocks from Feb 2025)")
