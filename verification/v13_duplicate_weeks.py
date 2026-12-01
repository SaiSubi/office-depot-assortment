"""Check every pair of weeks in the RAW sales data for copied rows.
A row 'matches' if store, product, units AND revenue are identical. Normal week-to-week overlap is low because
units/revenue change; a copied week matches ~100%."""
from pathlib import Path
import pandas as pd, numpy as np
s = pd.read_parquet(Path(__file__).resolve().parents[1] / "raw data" / "sales_weekly", columns=["week_start","store_id","product_id","units","revenue_usd"])
s["week_start"] = s.week_start.astype(str)
h = pd.util.hash_pandas_object(s[["store_id","product_id","units","revenue_usd"]], index=False).values
weeks = sorted(s.week_start.unique())
H = {w: np.unique(h[s.week_start.values == w]) for w in weeks}
n = {w: len(H[w]) for w in weeks}
rows = []
for i, a in enumerate(weeks):
    for b in weeks[:i]:
        k = np.intersect1d(H[a], H[b], assume_unique=True).size
        rows.append((a, b, k / n[a], k / n[b]))
d = pd.DataFrame(rows, columns=["week", "earlier_week", "share_of_week_copied", "share_of_earlier"])
d.to_csv("verification/output/v13_week_pair_overlap.csv", index=False)
best = d.sort_values("share_of_week_copied", ascending=False).drop_duplicates("week")
print("normal overlap with the most similar other week: median %.1f%%, p95 %.1f%%" %
      (100 * best.share_of_week_copied.median(), 100 * best.share_of_week_copied.quantile(.95)))
print("\nweeks whose rows match another week >= 20%:")
print(best[best.share_of_week_copied >= .2].sort_values("week").to_string(index=False))
