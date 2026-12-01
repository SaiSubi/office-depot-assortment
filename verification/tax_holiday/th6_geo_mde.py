"""th6: minimum detectable effect for a twin-store geo-test.
Null simulation on real data: pick N treated stores (all in one state -- realistic for a state-level
promotion -- or spread across TX+FL), a random W-week 'test' window, 8 pre weeks; estimator =
mean over pairs of [mean_post(D) - mean_pre(D)], D = log y_treated - mean log y_twins (k=3).
No effect is injected, so SD(estimator) = SE under H0;  MDE(80% power, 5% two-sided) = 2.80 * SE.
Only weeks outside tax-holiday / BTS / corrupted windows are used.
Outcomes: store total log revenue; log(1+units) of 'both_eligible' school supplies.
Designs: cross-state twins (TX->CA), cross-state twins across two states (TX+FL -> CA), within-state twins (TX->TX).
"""
import pandas as pd, numpy as np, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
rng = np.random.default_rng(11)
TW = pd.read_csv(f'{OUT}/th3_twins.csv')
TWW = pd.read_csv(f'{OUT}/th3_twins_within_TX.csv')
sw = pd.read_csv(f'{ROOT}/analysis/data/store_week_comp.csv', parse_dates=['week_start'])
P = pd.read_parquet(f'{OUT}/th2_panel_store_week_group.parquet', columns=['schema', 'grp', 'store_id', 'week_start', 'units'])
Y = {'store revenue (log $)': np.log(sw.pivot(index='week_start', columns='store_id', values='revenue_usd')),
     'school-supply units (log)': np.log1p(P[P.grp == 'both_eligible'].pivot(index='week_start', columns='store_id', values='units'))}
weeks = Y['store revenue (log $)'].index
BAD = [('2025-04-14', '2025-05-05'), ('2025-07-07', '2025-09-15'), ('2026-04-13', '2026-05-04'), ('2026-07-06', '2026-10-05')]
ok = np.array([not any(pd.Timestamp(a) <= w <= pd.Timestamp(b) for a, b in BAD) for w in weeks])

def Dmat(y, tw, k=3):
    t = tw[tw['rank'] <= k]
    return pd.DataFrame({s: y[s] - y[g.twin_id].mean(1) for s, g in t.groupby('store_id')})

designs = {'cross-state TX->CA': (TW[TW.design == 'TX->CA'], 'one'),
           'cross-state TX+FL->CA (both states)': (pd.concat([TW[TW.design == 'TX->CA'], TW[TW.design == 'FL->CA']]), 'mix'),
           'within-state TX->TX': (TWW, 'one')}
NS = [5, 10, 20, 40, 80]; WS = [1, 2, 4, 8]; PRE = 8; SIMS = 3000
rows = []
for yname, y in Y.items():
    for dname, (tw, mode) in designs.items():
        D = Dmat(y, tw).values  # weeks x pairs
        npairs = D.shape[1]
        for W in WS:
            starts = [i for i in range(PRE, len(weeks) - W + 1) if ok[i - PRE: i + W].all()]
            for N in NS:
                if N > npairs: continue
                est = np.empty(SIMS)
                for s in range(SIMS):
                    i = starts[rng.integers(len(starts))]
                    cols = rng.choice(npairs, N, replace=False)
                    x = D[:, cols]
                    est[s] = (x[i: i + W].mean(0) - x[i - PRE: i].mean(0)).mean()
                se = est.std(ddof=1)
                rows.append(dict(outcome=yname, design=dname, N_pairs=N, W_weeks=W, n_windows=len(starts),
                                 se_log=se, mde_log=2.80 * se, mde_pct=100 * (np.exp(2.80 * se) - 1)))
M = pd.DataFrame(rows)
M.to_csv(f'{OUT}/th6_geo_mde.csv', index=False)
pd.set_option('display.width', 250)
print(M.pivot_table(index=['outcome', 'design', 'N_pairs'], columns='W_weeks', values='mde_pct', sort=False).round(1).to_string())
