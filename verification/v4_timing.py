"""Is the spread in store-level exit / intro timing real, or just slow sellers taking longer to show a first/last sale?
Idea: if the chain switches a product on/off in all stores at once, FAST-selling stores should show their first/last
sale within a week or so of each other; only slow stores spread out. If fast stores also spread, the stagger is real."""
import pandas as pd, numpy as np
D = "analysis/data"
t = pd.read_csv(f"{D}/eda/product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week","eff_last_week"])
st = pd.read_csv(f"{D}/stores_comp.csv")[["store_id","state"]]
s = pd.read_parquet(f"{D}/sales_weekly_comp.parquet", columns=["week_start","store_id","product_id","units","avg_price_usd","price_outlier"])
W0 = pd.Timestamp("2025-02-03"); s["w"] = ((s.week_start - W0).dt.days // 7).astype("int16")
t["E"] = (t.eff_last_week - W0).dt.days // 7; t["F"] = (t.eff_first_week - W0).dt.days // 7
B = [0, .25, .5, 1, 2, 1e9]; L = ["<0.25/wk", "0.25-0.5", "0.5-1", "1-2", "2+/wk"]

# ---------- exits ----------
ex = t[t.exit_type.isin(["discontinued", "replaced", "clearance"])][["product_id","E","exit_type"]]
x = s.merge(ex, on="product_id")
pre = x[(x.w > x.E - 26) & (x.w <= x.E)].groupby(["product_id","store_id"]).units.sum() / 26
last = x.groupby(["product_id","store_id"]).w.max()
d = pd.DataFrame({"rate": pre, "last": last}).dropna().reset_index().merge(ex, on="product_id")
d["rel"] = d["last"] - d.E
d["bucket"] = pd.cut(d.rate, B, labels=L)
print("EXITS: store's last sale week minus the product's chain exit week, by how fast the item sold in that store")
g = d.groupby("bucket", observed=True).rel
print(pd.DataFrame({"pairs": g.size(), "p10": g.quantile(.1), "p25": g.quantile(.25), "median": g.median(),
                    "p75": g.quantile(.75), "p90": g.quantile(.9)}).to_string())
# shape of chain sales around the exit week, and price
x["rel"] = x.w - x.E
c = x[x.rel.between(-16, 8)].groupby("rel").units.sum() / ex.shape[0]
base = c.loc[-16:-9].mean()
print("chain units per exiting product, index (weeks -16..-9 = 100):", (c.loc[-8:6] / base * 100).round(0).astype(int).to_dict())
pr = x[~x.price_outlier & x.rel.between(-16, 4)]
pr = pr.groupby(pd.cut(pr.rel, [-17, -9, -5, -1, 4], labels=["-16..-9", "-8..-5", "-4..-1", "0..+4"]), observed=True)
print("avg price vs weeks -16..-9:", (pr.avg_price_usd.mean() / pr.avg_price_usd.mean().iloc[0]).round(3).to_dict())

# ---------- intros ----------
it = t[t.intro_type.isin(["new", "replacement"])][["product_id","F","intro_type"]]
y = s.merge(it, on="product_id")
first = y.groupby(["product_id","store_id"]).w.min().rename("S").reset_index()
y = y.merge(first, on=["product_id","store_id"])
post = y[(y.w >= y.S) & (y.w < y.S + 26)].groupby(["product_id","store_id"]).units.sum() / 26
f = first.set_index(["product_id","store_id"]).join(post.rename("rate")).reset_index().merge(it, on="product_id")
f["rel"] = f.S - f.F
f = f[f.S <= 87 - 26]                               # need 26 weeks after first sale to measure its rate
f["bucket"] = pd.cut(f.rate, B, labels=L)
print("\nINTROS: store's first sale week minus the product's chain entry week, by how fast it then sold in that store")
g = f.groupby("bucket", observed=True).rel
print(pd.DataFrame({"pairs": g.size(), "p10": g.quantile(.1), "p25": g.quantile(.25), "median": g.median(),
                    "p75": g.quantile(.75), "p90": g.quantile(.9)}).to_string())
# are some stores consistently early? residual lag after removing product x speed bucket, split products in halves
f["res"] = f.rel - f.groupby(["product_id","bucket"], observed=True).rel.transform("median")
h = f.assign(half=f.product_id % 2).groupby(["store_id","half"]).res.mean().unstack()
print(f"store early/late consistency across two halves of products: r = {h[0].corr(h[1]):.2f}")
print("mean residual lag by state (weeks):", f.merge(st, on="store_id").groupby("state").res.mean().round(2).to_dict())
fast = f[f.rate >= 1]
print(f"fast stores only (>=1/wk): {fast.rel.between(-1,1).mean():.0%} first sell within 1 week of chain entry, "
      f"{(fast.rel > 4).mean():.0%} more than 4 weeks after")
