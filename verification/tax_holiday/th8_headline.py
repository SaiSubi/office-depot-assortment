"""th8: headline table, implied elasticity bounds, dollar upper bounds."""
import pandas as pd, numpy as np, os
OUT = os.path.join(os.path.dirname(__file__), 'output')
R = pd.read_csv(f'{OUT}/th4_estimates.csv'); R['control'] = R.control.fillna('')
P = pd.read_parquet(f'{OUT}/th2_panel_store_week_group.parquet')
# register price cut = t/(1+t); typical combined rates (assumption): TX 8.25% (6.25 state + 2 local), FL 7.0% (6 + ~1 county surtax)
cut = {'TX': np.log(1 + 0.0825), 'FL': np.log(1 + 0.07)}
pick = [
 ('TX weekend 2025, naive TX vs CA, eligible', 'TX_BTS_2025 DiD', 'TX->CA', 'both_eligible', '', 1, 'TX'),
 ('TX weekend 2025, naive TX vs CA, NEVER-eligible (falsification)', 'TX_BTS_2025 DiD', 'TX->CA', 'nonseasonal_control', '', None, 'TX'),
 ('TX weekend 2025, TX vs FL, eligible-both (FL also tax-free)', 'TX_BTS_2025 DiD', 'TX->FL', 'both_eligible', '', None, 'TX'),
 ('TX weekend 2025, TX vs FL, TX-only items (TX free, FL taxed)', 'TX_BTS_2025 DiD', 'TX->FL', 'tx_only', '', 1, 'TX'),
 ('TX weekend 2025, mirror DDD TX-only minus FL-only items, TX vs FL (=2x effect)', 'TX_BTS_2025 DDD', 'TX->FL', 'tx_only', 'fl_only_tech_other', 2, 'TX'),
 ('FL Aug 2025 wks 08-11..25, FL vs TX, eligible minus never-eligible', 'FL_BTS_2025 DDD (wks 08-11..08-25)', 'FL->TX', 'both_eligible', 'nonseasonal_control', 1, 'FL'),
 ('FL Aug 2025 (4 wks), FL vs TX, eligible', 'FL_BTS_2025 DiD (Aug avg)', 'FL->TX', 'both_eligible', '', 1, 'FL'),
 ('FL Aug 2025 (4 wks), FL vs TX, FL-only tech', 'FL_BTS_2025 DiD (Aug avg)', 'FL->TX', 'fl_only_tech_other', '', 1, 'FL'),
 ('FL Aug 2025 (4 wks), FL vs TX, ink & toner', 'FL_BTS_2025 DiD (Aug avg)', 'FL->TX', 'fl_only_ink', '', 1, 'FL'),
 ('FL 2026 holiday start (Jul 20-Aug 2), FL vs TX, eligible', 'FL_BTS_2026 start DiD (wks 07-20,07-27)', 'FL->TX', 'both_eligible', '', 1, 'FL'),
 ('  placebo: same weeks 2025 (no FL holiday)', 'PLACEBO FL 2025 same wks (07-21; 07-28 has Fri-Sun holiday)', 'FL->TX', 'both_eligible', '', None, 'FL'),
 ('TX emergency-prep Apr 2025, batteries, TX vs FL (2 wks)', 'TX_EP_2025 DiD (pooled)', 'TX->FL', 'ep_std_batteries', '', 1, 'TX'),
 ('TX emergency-prep Apr 2026, batteries, TX vs CA (2 wks)', 'TX_EP_2026 DiD (pooled)', 'TX->CA', 'ep_std_batteries', '', 1, 'TX'),
]
rows = []
for lab, t, d, g, c, mult, s in pick:
    r = R[(R.test == t) & (R.design == d) & (R.group == g) & (R.control == c)].iloc[0]
    est, se = r.est_log, r.se_placebo
    lo, hi = est - 1.96 * se, est + 1.96 * se
    row = dict(estimate=lab, pct=100 * (np.exp(est) - 1), se_placebo_pts=100 * se, se_cluster_pts=100 * r.se_cluster if pd.notna(r.se_cluster) else np.nan,
               ci95_lo_pct=100 * (np.exp(lo) - 1), ci95_hi_pct=100 * (np.exp(hi) - 1), p_placebo=r.p_placebo)
    if mult:
        row['elasticity_point'] = -(est / mult) / cut[s]
        row['elasticity_95_bound'] = -(hi / mult) / cut[s]  # most negative (most elastic) value consistent with data
    rows.append(row)
H = pd.DataFrame(rows)
H.to_csv(f'{OUT}/th8_headline.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
print(H.round(2).to_string(index=False))
# dollar upper bound for TX weekend: eligible revenue per TX store in holiday week x 95% upper lift (mirror DDD /2)
rev = P[(P.state == 'TX') & (P.week_start == '2025-08-04') & P.grp.isin(['both_eligible', 'tx_only'])].groupby('store_id').revenue_usd.sum()
r = H.iloc[4]; hi = np.log(1 + r.ci95_hi_pct / 100) / 2
print(f'\nTX eligible revenue per store, holiday week: ${rev.mean():,.0f}; 95% upper bound of lift {100*hi:.1f}% -> <= ${rev.mean()*hi:,.0f}/store, <= ${rev.sum()*hi:,.0f} across 95 TX stores')
rev = P[(P.state == 'FL') & (P.week_start.between('2025-08-04', '2025-08-25')) & P.grp.isin(['both_eligible', 'fl_only_tech_other', 'fl_only_ink'])].groupby('store_id').revenue_usd.sum()
r = H.iloc[6]; hi = np.log(1 + r.ci95_hi_pct / 100)
print(f'FL eligible revenue per store, Aug 4-31: ${rev.mean():,.0f}; 95% upper bound (both-eligible) {100*hi:.1f}% -> <= ${rev.mean()*hi:,.0f}/store')
