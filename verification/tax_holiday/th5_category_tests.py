"""th5: cross-category tests (state-pooled), robust to store noise.
Cells = subsegment x (TX-eligible?, FL-eligible?) split by the price caps.
For each cell and a state pair (A vs B) the abnormal log ratio
    A_s = [log U_A,s(event weeks) - log U_B,s(event weeks)] - [same in baseline weeks]
is regressed on eligibility-type dummies + the cell's chain-wide BTS seasonality amplitude
(controls for categories that are more seasonal being more exposed to school-calendar shifts).
Also: Florida's 2025-08-01 permanent exemption for AA/AAA/C/D/9V batteries & smoke/CO alarms
(year-over-year Feb-Jun 2026 vs Feb-Jun 2025, ranked against all other cells = placebo).
"""
import pandas as pd, numpy as np, os
import statsmodels.formula.api as smf
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
el = pd.read_csv(f'{OUT}/th1_product_eligibility.csv')
st = pd.read_csv(f'{ROOT}/analysis/data/stores_comp.csv')[['store_id', 'state']]
el['cell'] = el.subsegment + ' | TX' + el.tx_bts.astype(int).astype(str) + ' FL' + el.fl_bts.astype(int).astype(str)
d = pd.read_parquet(f'{ROOT}/analysis/data/sales_weekly_comp.parquet', columns=['week_start', 'store_id', 'product_id', 'units', 'revenue_usd'])
d = d.merge(st, on='store_id').merge(el[['product_id', 'cell', 'tx_bts', 'fl_bts', 'bts_group', 'fl_perm_exempt']], on='product_id')
nst = st.state.value_counts()
G = d.groupby(['cell', 'state', 'week_start']).units.sum().unstack('state').fillna(0)
G = G / nst[G.columns]  # units per store
meta = el.groupby('cell').agg(tx=('tx_bts', 'max'), fl=('fl_bts', 'max'), grp=('bts_group', 'first'),
                             rev=('revenue_usd', 'sum'), perm=('fl_perm_exempt', 'max'))
cells = G.index.get_level_values(0).unique()

def per(cell, wlist):
    x = G.loc[cell]
    x = x[x.index.isin(pd.to_datetime(wlist))]
    return x.mean()

def wk(a, b):
    return pd.date_range(a, b, freq='7D')

BASE25 = wk('2025-06-02', '2025-06-30')
rows = []
def abnormal(A, B, ev, base, name, min_units=3.0):
    out = []
    for c in cells:
        e = per(c, ev); b = per(c, base)
        if min(b[A], b[B]) < min_units:  # per-store-week units in baseline
            continue
        allst = G.loc[c].sum(1)
        seas = np.log(allst[allst.index.isin(wk('2025-07-28', '2025-08-25'))].mean() + 1e-9) - np.log(allst[allst.index.isin(BASE25)].mean())
        out.append(dict(test=name, cell=c, A=A, B=B, abn=np.log((e[A] + .01) / (e[B] + .01)) - np.log((b[A] + .01) / (b[B] + .01)),
                        seas=seas, base_units=min(b[A], b[B])))
    o = pd.DataFrame(out).merge(meta, left_on='cell', right_index=True)
    o['type'] = np.select([o.tx & o.fl, o.tx & ~o.fl, ~o.tx & o.fl], ['both', 'tx_only', 'fl_only'], 'neither')
    return o

tests = [
    ('TX weekend 2025-08-04, TX vs FL', 'TX', 'FL', wk('2025-08-04', '2025-08-04'), BASE25),
    ('TX weekend 2025-08-04, TX vs CA', 'TX', 'CA', wk('2025-08-04', '2025-08-04'), BASE25),
    ('FL Aug 2025 (wks 08-11..08-25, no TX holiday), FL vs TX', 'FL', 'TX', wk('2025-08-11', '2025-08-25'), BASE25),
    ('FL Aug 2025 (wks 08-04..08-25), FL vs CA', 'FL', 'CA', wk('2025-08-04', '2025-08-25'), BASE25),
    ('FL Jul-20..Aug-2 2026 holiday start, FL vs TX', 'FL', 'TX', wk('2026-07-20', '2026-07-27'), wk('2026-06-01', '2026-06-29')),
    ('PLACEBO same weeks 2025 (no FL holiday), FL vs TX', 'FL', 'TX', wk('2025-07-14', '2025-07-21'), BASE25),
    ('PLACEBO TX vs FL week 2025-07-21 (no holiday)', 'TX', 'FL', wk('2025-07-21', '2025-07-21'), BASE25),
    ('PLACEBO TX vs FL week 2025-09-08 (no holiday)', 'TX', 'FL', wk('2025-09-08', '2025-09-08'), wk('2025-06-02', '2025-06-30')),
]
allo, reg = [], []
for name, A, B, ev, base in tests:
    o = abnormal(A, B, ev, base, name)
    allo.append(o)
    o['w'] = np.sqrt(o.rev)
    for spec, f in [('raw', 'abn ~ C(type, Treatment("neither"))'), ('seas_ctrl', 'abn ~ C(type, Treatment("neither")) + seas')]:
        m = smf.wls(f, data=o, weights=o.w).fit(cov_type='HC1')
        for k in ['both', 'tx_only', 'fl_only']:
            key = f'C(type, Treatment("neither"))[T.{k}]'
            if key in m.params:
                reg.append(dict(test=name, spec=spec, type=k, coef=m.params[key], se=m.bse[key], n_cells=int(m.nobs),
                                n_type=int((o.type == k).sum())))
O = pd.concat(allo); R = pd.DataFrame(reg)
O.to_csv(f'{OUT}/th5_cell_abnormal.csv', index=False); R.to_csv(f'{OUT}/th5_category_regressions.csv', index=False)
pd.set_option('display.width', 250)
print(R.pivot_table(index=['test', 'spec'], columns='type', values=['coef', 'se'], sort=False).round(3).to_string())
print(O.groupby(['test', 'type']).abn.describe()[['count', '50%', 'std']].round(3).to_string())

# ---------------- Florida permanent exemption (batteries, smoke/CO alarms) from 2025-08-01 -------------
pre = wk('2025-02-03', '2025-06-30'); post = wk('2026-02-02', '2026-06-29')
pr = []
for c in cells:
    a = per(c, pre); b = per(c, post)
    if a.min() < 1: continue
    for B in ['CA', 'TX']:
        pr.append(dict(cell=c, B=B, yoy_rel=np.log(b['FL'] / a['FL']) - np.log(b[B] / a[B]), base=a.min()))
PR = pd.DataFrame(pr).merge(meta, left_on='cell', right_index=True)
# also a direct product-level battery group
bat = d[d.fl_perm_exempt].groupby(['state', 'week_start']).units.sum().unstack('state') / nst
PR.to_csv(f'{OUT}/th5_fl_perm_exemption_cells.csv', index=False)
for B in ['CA', 'TX']:
    x = PR[PR.B == B]
    tgt = x[x.perm]
    print(f'\nFL permanent exemption, FL vs {B}: YoY relative change of exempt cells:')
    for _, r in tgt.iterrows():
        pctl = (x.yoy_rel < r.yoy_rel).mean()
        print(f'   {r.cell[:70]:70s} {100*(np.exp(r.yoy_rel)-1):6.1f}%  percentile among {len(x)} cells = {pctl:.2f}')
    print(f'   placebo distribution (all non-exempt cells): median {100*x[~x.perm].yoy_rel.median():.1f} log-pts, sd {100*x[~x.perm].yoy_rel.std():.1f}')
b = bat.copy(); b['m'] = b.index.to_period('M')
mon = b.groupby('m')[['CA', 'FL', 'TX']].mean()
mon['FL_vs_CA'] = np.log(mon.FL / mon.CA); mon['FL_vs_TX'] = np.log(mon.FL / mon.TX)
mon.to_csv(f'{OUT}/th5_fl_battery_monthly.csv')
print(mon.round(2).to_string())
