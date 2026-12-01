"""th7: slide-ready figures (event paths, state BTS calendars, geo-test MDE)."""
import pandas as pd, numpy as np, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(__file__), 'output')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
C = {'both_eligible': '#1f4e79', 'tx_only': '#c55a11', 'nonseasonal_control': '#7f7f7f', 'fl_only_tech_other': '#548235'}
L = {'both_eligible': 'Eligible in TX & FL (pens, notebooks...)', 'tx_only': 'TX-only eligible (copy paper, index cards)',
     'nonseasonal_control': 'Never eligible (breakroom, furniture...)', 'fl_only_tech_other': 'FL-only eligible (computers, accessories)'}
PT = pd.read_csv(f'{OUT}/th4_event_paths.csv'); PT['control'] = PT.control.fillna('')
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, des, ttl in [(ax[0], 'TX->CA', 'Texas vs California twins'), (ax[1], 'TX->FL', 'Texas vs Florida twins (similar school calendars)')]:
    for g in ['both_eligible', 'tx_only', 'fl_only_tech_other', 'nonseasonal_control']:
        x = PT[(PT.test == 'TX_BTS_2025 DiD') & (PT.design == des) & (PT.group == g) & (PT.control == '')]
        a.plot(x.rel_week, 100 * (np.exp(x.est) - 1), marker='o', ms=3, color=C[g], label=L[g])
    a.axvline(0, color='k', lw=.8, ls='--'); a.axhline(0, color='k', lw=.5)
    a.set_title(ttl); a.set_xlabel('weeks relative to TX holiday week (Aug 8-10, 2025)')
ax[0].set_ylabel('units vs twins, % (baseline = June)'); ax[1].legend(fontsize=8, loc='lower left')
fig.suptitle('Texas back-to-school tax weekend: lift appears in EVERY category vs CA (school calendar), and in none vs FL')
fig.tight_layout(); fig.savefig(f'{OUT}/fig1_tx_bts_event_paths.png', dpi=160)

P = pd.read_parquet(f'{OUT}/th2_panel_store_week_group.parquet')
x = P[(P.grp == 'both_eligible')].groupby(['state', 'week_start']).units.mean().unstack('state')
x = x[(x.index >= '2025-06-02') & (x.index <= '2025-09-29')]
fig, a = plt.subplots(figsize=(7, 3.6))
for s, c in [('CA', '#7f7f7f'), ('TX', '#c55a11'), ('FL', '#1f4e79')]:
    a.plot(x.index, x[s] / x[s].iloc[:5].mean(), marker='o', ms=3, label=s, color=c)
a.axvspan(pd.Timestamp('2025-08-04'), pd.Timestamp('2025-08-10'), color='#c55a11', alpha=.15, label='TX holiday week')
a.axvspan(pd.Timestamp('2025-07-28'), pd.Timestamp('2025-08-31'), color='#1f4e79', alpha=.07, label='FL holiday month')
a.set_ylabel('eligible-supply units per store\n(index, June = 1)'); a.legend(fontsize=8)
a.set_title('2025 BTS: TX & FL peak a week before CA;\nTX (weekend holiday) is no spikier than FL (month-long)', fontsize=10)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(f'{OUT}/fig2_bts_calendar_by_state.png', dpi=160)

M = pd.read_csv(f'{OUT}/th6_geo_mde.csv')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, W in [(ax[0], 1), (ax[1], 4)]:
    for (o, d), g in M[M.W_weeks == W].groupby(['outcome', 'design']):
        if o != 'store revenue (log $)': continue
        a.plot(g.N_pairs, g.mde_pct, marker='o', label=d)
    a.set_xscale('log'); a.set_xticks([5, 10, 20, 40, 80]); a.set_xticklabels([5, 10, 20, 40, 80])
    a.set_title(f'{W}-week test, store revenue'); a.set_xlabel('number of treated stores (twin pairs)')
ax[0].set_ylabel('minimum detectable lift, %\n(80% power, 5% two-sided)'); ax[0].legend(fontsize=8)
fig.suptitle('Geo-test MDE: cross-state twins hit a ~20% (1-wk) / ~9% (4-wk) floor; within-state twins keep improving')
fig.tight_layout(); fig.savefig(f'{OUT}/fig3_geo_test_mde.png', dpi=160)
print('figures written')
