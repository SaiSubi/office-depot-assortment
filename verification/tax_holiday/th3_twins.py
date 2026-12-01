"""th3: cross-state twin stores.
Each TX / FL store is matched to CA stores (and, for TX-vs-FL designs, FL stores to TX stores)
on (i) correlation of demeaned log weekly revenue, (ii) size (log mean weekly revenue),
(iii) category mix (segment revenue shares).  Matching uses 'clean' weeks only
(holiday / BTS windows and the corrupted Aug-2026 weeks are excluded) in 2025-02..2025-12;
fit is evaluated out-of-sample on clean weeks 2026-01..2026-06.
"""
import pandas as pd, numpy as np, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
rng = np.random.default_rng(7)

EXCL = [('2025-04-14', '2025-05-05'), ('2025-05-19', '2025-06-02'), ('2025-07-07', '2025-09-15'),
        ('2026-04-13', '2026-05-04'), ('2026-05-18', '2026-06-01'), ('2026-07-06', '2026-09-14')]

def clean_mask(w):
    w = pd.to_datetime(pd.Series(w))
    m = pd.Series(True, index=w.index)
    for a, b in EXCL:
        m &= ~w.between(a, b)
    return m.values

sw = pd.read_csv(f'{ROOT}/analysis/data/store_week_comp.csv', parse_dates=['week_start'])
st = pd.read_csv(f'{ROOT}/analysis/data/stores_comp.csv')
Y = np.log(sw.pivot(index='week_start', columns='store_id', values='revenue_usd'))
weeks = Y.index
cm = clean_mask(weeks)
train = cm & (weeks < '2026-01-01')
test = cm & (weeks >= '2026-01-01') & (weeks < '2026-07-01')
print('clean train weeks', train.sum(), 'clean test weeks', test.sum())

# category mix (segment shares, full window)
el = pd.read_csv(f'{OUT}/th1_product_eligibility.csv')[['product_id']]
prod = pd.read_csv(f'{ROOT}/analysis/data/products_comp.csv', usecols=['product_id', 'segment'])
d = pd.read_parquet(f'{ROOT}/analysis/data/sales_weekly_comp.parquet', columns=['store_id', 'product_id', 'revenue_usd'])
mix = d.merge(prod, on='product_id').groupby(['store_id', 'segment']).revenue_usd.sum().unstack(fill_value=0)
mix = mix.div(mix.sum(1), axis=0)
del d

def match(treat_ids, pool_ids, k=3, weeks_mask=train):
    Yt = Y.loc[weeks_mask]
    Z = Yt - Yt.mean()
    C = np.corrcoef(Z[treat_ids].T.values, Z[pool_ids].T.values)[:len(treat_ids), len(treat_ids):]
    size = Yt.mean()
    Ds = np.abs(size[treat_ids].values[:, None] - size[pool_ids].values[None, :])
    M = mix.loc[treat_ids].values; P = mix.loc[pool_ids].values
    Dm = np.sqrt(((M[:, None, :] - P[None, :, :])**2).sum(-1))
    def z(a): return (a - a.mean()) / a.std()
    score = z(1 - C) + z(Ds) + z(Dm)  # equal weights
    rows = []
    for i, t in enumerate(treat_ids):
        o = np.argsort(score[i])[:k]
        for r, j in enumerate(o):
            rows.append((t, pool_ids[j], r + 1, C[i, j], Ds[i, j], Dm[i, j], score[i, j]))
    return pd.DataFrame(rows, columns=['store_id', 'twin_id', 'rank', 'corr_train', 'size_gap_log', 'mix_dist', 'score'])

ca = st.loc[st.state == 'CA', 'store_id'].tolist()
tx = st.loc[st.state == 'TX', 'store_id'].tolist()
fl = st.loc[st.state == 'FL', 'store_id'].tolist()
tw = pd.concat([match(tx, ca).assign(design='TX->CA'), match(fl, ca).assign(design='FL->CA'),
                match(fl, tx).assign(design='FL->TX'), match(tx, fl).assign(design='TX->FL')])
tw.to_csv(f'{OUT}/th3_twins.csv', index=False)

# ---- fit quality, out of sample (2026 H1 clean weeks) ----
def fit_stats(pairs, label, k):
    res = []
    for t, g in pairs.groupby('store_id'):
        tw_ids = g.sort_values('rank').twin_id.values[:k]
        yt = Y.loc[test, t]; yc = Y.loc[test, tw_ids].mean(1)
        # level-adjust with the training-period gap (what a DiD would do)
        gap = (Y.loc[train, t] - Y.loc[train, tw_ids].mean(1)).mean()
        dd = yt - yc - gap
        res.append((t, np.corrcoef(yt, yc)[0, 1], dd.std(), np.sqrt((dd**2).mean())))
    r = pd.DataFrame(res, columns=['store_id', 'corr_test', 'sd_diff', 'rmse_diff'])
    return dict(design=label, k=k, n=len(r), corr_test_median=r.corr_test.median(),
                sd_weekly_diff_median=r.sd_diff.median(), rmse_median=r.rmse_diff.median())

out = []
for des in ['TX->CA', 'FL->CA', 'FL->TX']:
    p = tw[tw.design == des]
    for k in [1, 3]:
        out.append(fit_stats(p, des + ' matched', k))
    # benchmarks: random twin from the pool, and the whole-pool average
    pool = {'TX->CA': ca, 'FL->CA': ca, 'FL->TX': tx}[des]
    rnd = p[p['rank'] == 1].copy(); rnd['twin_id'] = rng.choice(pool, len(rnd))
    out.append(fit_stats(rnd, des + ' random twin', 1))
    allp = pd.DataFrame([(t, c, i + 1) for t in p.store_id.unique() for i, c in enumerate(pool)], columns=['store_id', 'twin_id', 'rank'])
    out.append(fit_stats(allp, des + ' state average', len(pool)))
# within-state benchmark (TX -> other TX stores)
w = match(tx, tx, k=4); w = w[w.store_id != w.twin_id]; w['rank'] = w.groupby('store_id').cumcount() + 1
out.append(fit_stats(w, 'TX->TX within-state matched', 3))
w.to_csv(f'{OUT}/th3_twins_within_TX.csv', index=False)
fit = pd.DataFrame(out)
fit.to_csv(f'{OUT}/th3_twin_fit.csv', index=False)
print(fit.round(3).to_string())
print(tw[tw['rank'] == 1].groupby('design')[['corr_train', 'size_gap_log', 'mix_dist']].median().round(3))
print('distinct CA twins used (rank1):', tw[(tw['rank'] == 1) & tw.design.str.endswith('CA')].twin_id.nunique(), 'of', len(ca))
