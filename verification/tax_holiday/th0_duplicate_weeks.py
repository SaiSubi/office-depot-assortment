"""th0: data-integrity check -- are some weeks exact copies of other weeks?
Compares store x product unit vectors between every pair of weeks (comp data) and
also checks the raw feed for the same pairs."""
import pandas as pd, numpy as np, glob, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
d = pd.read_parquet(f'{ROOT}/analysis/data/sales_weekly_comp.parquet',
                    columns=['week_start', 'store_id', 'product_id', 'units'])
weeks = sorted(d.week_start.unique())
weeks = [pd.Timestamp(w) for w in weeks]
rows = []
by = {pd.Timestamp(w): g.set_index(['store_id', 'product_id']).units for w, g in d.groupby('week_start')}
for i, a in enumerate(weeks):
    x = by[a]
    for b in weeks[i+1:]:
        y = by[b]
        j = x.index.intersection(y.index)
        if len(j) == 0: continue
        eq = (x.loc[j].values == y.loc[j].values).mean()
        rows.append((pd.Timestamp(a).date(), pd.Timestamp(b).date(), len(x), len(y), len(j),
                     len(j)/max(len(x), len(y)), eq))
r = pd.DataFrame(rows, columns=['week_a', 'week_b', 'rows_a', 'rows_b', 'rows_overlap',
                                'overlap_share', 'share_units_equal'])
r['score'] = r.overlap_share * r.share_units_equal
r = r.sort_values('score', ascending=False)
r.to_csv(f'{OUT}/th0_week_pair_similarity.csv', index=False)
print(r.head(12).to_string())
print('\nbaseline (median pair score):', round(float(r.score.median()), 3))
# raw feed check for the flagged pairs (all stores incl. non-comp)
import pyarrow.dataset as ds
dset = ds.dataset(f'{ROOT}/raw data/sales_weekly', format='parquet')
flag = r[r.score > 0.3]
need = sorted(set(flag.week_a) | set(flag.week_b))
raw = dset.to_table(columns=['week_start', 'store_id', 'product_id', 'units', 'days_with_sales'],
                    filter=ds.field('week_start').isin([pd.Timestamp(w).date() for w in need])).to_pandas()
rb = {w: g.set_index(['store_id', 'product_id']) for w, g in raw.groupby('week_start')}
out = []
for _, q in flag.iterrows():
    x, y = rb[q.week_a], rb[q.week_b]
    j = x.index.intersection(y.index)
    out.append((q.week_a, q.week_b, len(x), len(y), len(j),
                (x.loc[j].units.values == y.loc[j].units.values).mean(),
                (x.loc[j].days_with_sales.values == y.loc[j].days_with_sales.values).mean()))
o = pd.DataFrame(out, columns=['week_a', 'week_b', 'raw_rows_a', 'raw_rows_b', 'raw_overlap', 'raw_units_equal', 'raw_days_equal'])
print(o.to_string())
o.to_csv(f'{OUT}/th0_raw_check.csv', index=False)
