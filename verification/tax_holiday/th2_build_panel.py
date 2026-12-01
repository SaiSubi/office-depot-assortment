"""th2: aggregate weekly sales to store x week x eligibility group (several groupings)."""
import pandas as pd, numpy as np, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
el = pd.read_csv(f'{OUT}/th1_product_eligibility.csv')
d = pd.read_parquet(f'{ROOT}/analysis/data/sales_weekly_comp.parquet',
                    columns=['week_start', 'store_id', 'product_id', 'units', 'revenue_usd'])
d = d.merge(el[['product_id', 'bts_group', 'bts_fine', 'ep_group']], on='product_id', how='left')
parts = []
for sch in ['bts_group', 'bts_fine', 'ep_group']:
    x = d[d[sch].fillna('') != ''].groupby([sch, 'store_id', 'week_start'], observed=True)[['units', 'revenue_usd']].sum().reset_index()
    parts.append(x.rename(columns={sch: 'grp'}).assign(schema=sch))
x = d.groupby(['store_id', 'week_start'])[['units', 'revenue_usd']].sum().reset_index().assign(grp='total', schema='total')
parts.append(x)
panel = pd.concat(parts, ignore_index=True)
# complete grid (missing = 0 sales)
st = pd.read_csv(f'{ROOT}/analysis/data/stores_comp.csv')[['store_id', 'state']]
weeks = np.sort(d.week_start.unique())
full = []
for (sch, g), _ in panel.groupby(['schema', 'grp']):
    idx = pd.MultiIndex.from_product([st.store_id, weeks], names=['store_id', 'week_start'])
    full.append(pd.DataFrame(index=idx).reset_index().assign(schema=sch, grp=g))
full = pd.concat(full, ignore_index=True)
panel = full.merge(panel, on=['schema', 'grp', 'store_id', 'week_start'], how='left').fillna({'units': 0, 'revenue_usd': 0})
panel = panel.merge(st, on='store_id')
panel.to_parquet(f'{OUT}/th2_panel_store_week_group.parquet', index=False)
print(panel.shape)
print(panel.groupby(['schema', 'grp']).units.mean().round(1).to_string())
