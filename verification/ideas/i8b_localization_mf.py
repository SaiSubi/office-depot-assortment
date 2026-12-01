"""Idea check 8b: can a low-rank (matrix-factorisation) store x product model fitted on 2025 predict 2026
store x product sales better than the uniform-chain baseline (product popularity x store size)?
Also counts 'assortment gaps': products selling broadly that a store never sold in 88 weeks."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "analysis" / "data"
s = pd.read_parquet(D / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units", "revenue_usd"])
s["yr"] = np.select([(s.week_start >= "2025-02-03") & (s.week_start <= "2025-10-06"), (s.week_start >= "2026-02-02") & (s.week_start <= "2026-10-05")], [2025, 2026], 0)
allx = s.groupby(["product_id", "store_id"]).units.sum()
s = s[s.yr > 0]
x = s.groupby(["product_id", "store_id", "yr"]).units.sum().unstack(fill_value=0)
tot = x.groupby(level=0).sum(); cnt = x.groupby(level=0).size()
keep = tot[(tot[2025] >= 400) & (tot[2026] >= 400)].index.intersection(cnt[cnt >= 200].index)
stores = sorted(s.store_id.unique())
X = {y: x[y].loc[keep].unstack(fill_value=0).reindex(columns=stores, fill_value=0) for y in [2025, 2026]}
A, Bm = np.log1p(X[2025].values), np.log1p(X[2026].values)
def additive(M):
    mu = M.mean(); r = M.mean(1, keepdims=True) - mu; c = M.mean(0, keepdims=True) - mu
    return mu + r + c
baseA = additive(A); IA = A - baseA
baseB_from_A = additive(A)  # level from 2025 (ignores the YoY level shift; evaluate on demeaned targets)
IB = Bm - additive(Bm)      # 2026 interaction (target)
print("matrix", A.shape)
print(f"baseline (no localisation) interaction prediction: corr 0, RMSE {np.sqrt((IB**2).mean()):.4f}")
print(f"raw 2025 interaction as predictor: corr {np.corrcoef(IA.ravel(), IB.ravel())[0,1]:.3f}, RMSE {np.sqrt(((IB-IA)**2).mean()):.4f}")
U, S, Vt = np.linalg.svd(IA, full_matrices=False)
for k in [2, 5, 10, 20, 40]:
    P = (U[:, :k] * S[:k]) @ Vt[:k]
    b = (P.ravel() @ IB.ravel()) / (P.ravel() @ P.ravel())
    print(f"rank-{k:2d} MF: corr {np.corrcoef(P.ravel(), IB.ravel())[0,1]:.3f}, RMSE (scaled) {np.sqrt(((IB-b*P)**2).mean()):.4f}, var share of 2025 interaction {(S[:k]**2).sum()/(S**2).sum():.2f}")
# assortment gaps: products sold in >=80% of stores over the full window, zero units at a store over 88 weeks
a = allx.unstack(fill_value=0).reindex(columns=stores, fill_value=0)
broad = a[(a > 0).mean(1) >= .8]
gaps = (broad == 0).sum(1)
print(f"products sold in >=80% of stores: {len(broad)}; store-product gaps among them: {int(gaps.sum())} ({gaps.sum()/broad.size:.1%} of cells); stores with >=50 such gaps: {int(((broad==0).sum(0)>=50).sum())}")
