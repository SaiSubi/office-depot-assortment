"""th4: tax-holiday event studies with twin stores, DiD / DDD, placebo-in-time inference.

Outcome: log(1+units) of a product group in a store-week.  For a treated store t with twins C(t):
    D_t(w) = y_t(w) - mean_{c in C(t)} y_c(w)
    a_t(w) = D_t(w) - mean_{b in baseline(w0)} D_t(b)          (baseline = weeks w0-9 .. w0-5)
DiD(w) = mean_t a_t(w);  DDD(w) = DiD_elig(w) - DiD_ctrl(w).
Inference: (1) store-clustered SE = sd_t / sqrt(n)  (ignores state-week shocks, too small);
           (2) placebo-in-time: the same one-week statistic for every 'clean' week (no holiday,
               no BTS season, no corrupted weeks) -> SD of that null = realistic SE.
Pooled variant (small EP groups): y = log(sum of units over treated stores) vs log(sum over twins).
"""
import pandas as pd, numpy as np, os, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
P = pd.read_parquet(f'{OUT}/th2_panel_store_week_group.parquet')
TW = pd.read_csv(f'{OUT}/th3_twins.csv')
K = 3
weeks = pd.DatetimeIndex(np.sort(P.week_start.unique()))
W = {w: i for i, w in enumerate(weeks)}
U = {g: np.log1p(x.pivot(index='week_start', columns='store_id', values='units')) for g, x in P.groupby('grp')}
RAW = {g: x.pivot(index='week_start', columns='store_id', values='units') for g, x in P.groupby('grp')}
CORRUPT = pd.to_datetime(['2026-08-03', '2026-08-10', '2026-08-17', '2026-08-24', '2026-08-31'])
NOT_NULL = [('2025-04-14', '2025-05-05'), ('2025-07-07', '2025-09-15'), ('2026-04-13', '2026-05-04'),
            ('2026-07-06', '2026-09-14'), ('2025-11-17', '2026-01-05')]  # holidays, BTS, corrupted, Xmas
def is_null_week(w):
    return not any(pd.Timestamp(a) <= w <= pd.Timestamp(b) for a, b in NOT_NULL)

def twin_map(design):
    t = TW[(TW.design == design) & (TW['rank'] <= K)]
    return {s: g.twin_id.tolist() for s, g in t.groupby('store_id')}

def D_matrix(grp, design, pooled=False):
    tm = twin_map(design)
    if pooled:
        R = RAW[grp]
        tr = list(tm); tw = [c for s in tr for c in tm[s]]
        return pd.DataFrame({'pooled': np.log(R[tr].sum(1) + 1) - np.log(R[tw].sum(1) / K + 1)})
    Y = U[grp]
    return pd.DataFrame({s: Y[s] - Y[c].mean(1) for s, c in tm.items()})

def a_matrix(D, w0, base=(-9, -5)):
    i0 = W[pd.Timestamp(w0)]
    b = D.iloc[i0 + base[0]: i0 + base[1] + 1].mean()
    return D - b

def stat_path(grp, design, w0, ctrl=None, rel=range(-6, 7), pooled=False):
    D = D_matrix(grp, design, pooled)
    if ctrl is not None:
        D = D - D_matrix(ctrl, design, pooled)
    A = a_matrix(D, w0)
    i0 = W[pd.Timestamp(w0)]
    rows = []
    for r in rel:
        if 0 <= i0 + r < len(weeks):
            v = A.iloc[i0 + r]
            rows.append((r, weeks[i0 + r].date(), v.mean(), v.std() / np.sqrt(len(v)) if len(v) > 1 else np.nan))
    return pd.DataFrame(rows, columns=['rel_week', 'week', 'est', 'se_cluster'])

BASE_BAD = NOT_NULL[:4]  # baseline weeks may include Christmas, not holidays/BTS/corrupted weeks
def ok_base(w):
    return not any(pd.Timestamp(a) <= w <= pd.Timestamp(b) for a, b in BASE_BAD)

def null_dist(grp, design, ctrl=None, pooled=False, span=1):
    """one-week (or span-week mean) abnormal statistic at every clean week."""
    D = D_matrix(grp, design, pooled)
    if ctrl is not None:
        D = D - D_matrix(ctrl, design, pooled)
    vals = []
    for i in range(9, len(weeks) - span + 1):
        ws = weeks[i: i + span]
        bs = weeks[i - 9: i - 4]
        good_b = [j for j in range(i - 9, i - 4) if ok_base(weeks[j])]
        if all(ok_base(w) for w in ws) and len(good_b) >= 2:  # event weeks: any non-holiday/BTS/corrupted week
            vals.append((D.iloc[i: i + span].mean() - D.iloc[good_b].mean()).mean())
    return np.array(vals)

def summarize(name, grp, design, w0, ctrl=None, pooled=False, weeks_avg=(0,), note=''):
    path = stat_path(grp, design, w0, ctrl, pooled=pooled)
    est = path.set_index('rel_week').loc[list(weeks_avg), 'est'].mean()
    se_c = path.set_index('rel_week').loc[list(weeks_avg), 'se_cluster'].mean()
    nd = null_dist(grp, design, ctrl, pooled, span=len(weeks_avg))
    sd0 = nd.std(ddof=1)
    p_emp = (np.abs(nd) >= abs(est)).mean()
    pre = path[path.rel_week.between(-4, -1)].est.mean()
    post = path[path.rel_week.between(1, 3)].est.mean()
    return dict(test=name, design=design, group=grp, control=ctrl or '', event_week=str(w0)[:10],
                weeks=str(list(weeks_avg)), est_log=est, pct=100 * (np.exp(est) - 1), se_cluster=se_c,
                se_placebo=sd0, z_placebo=est / sd0, p_placebo=p_emp, n_placebo=len(nd),
                pre_m4_m1=pre, post_p1_p3=post, note=note), path.assign(test=name, design=design, group=grp, control=ctrl or '')

res, paths = [], []
def run(*a, **k):
    r, p = summarize(*a, **k); res.append(r); paths.append(p)

# ---------------- Texas back-to-school 2025 (Fri-Sun Aug 8-10 -> week of 2025-08-04) -------------
w = '2025-08-04'
for des in ['TX->CA', 'TX->FL']:
    for g in ['both_eligible', 'tx_only', 'fl_only_tech_other', 'fl_only_ink', 'bts_ineligible', 'nonseasonal_control', 'total']:
        run('TX_BTS_2025 DiD', g, des, w)
    run('TX_BTS_2025 DDD', 'both_eligible', des, w, ctrl='nonseasonal_control')
    run('TX_BTS_2025 DDD', 'both_eligible', des, w, ctrl='bts_ineligible')
    run('TX_BTS_2025 DDD', 'tx_only', des, w, ctrl='fl_only_tech_other')
    run('TX_BTS_2025 DDD price-cap (pooled)', 'calculators_lt100', des, w, ctrl='calculators_ge100', pooled=True, note='same category, <$100 eligible vs >=$100 taxable')
    run('TX_BTS_2025 DDD price-cap (pooled)', 'backpacks_lt100', des, w, ctrl='backpacks_ge100', pooled=True, note='same category, <$100 eligible vs >=$100 taxable')
    run('TX_BTS_2025 DDD', 'copy_colored_paper', des, w, ctrl='ink_toner', note='copy paper TX-eligible; ink not')
# ---------------- Texas back-to-school 2026 (Aug 7-9 -> week of 2026-08-03) -- DATA SUSPECT ------
for des in ['TX->CA', 'TX->FL']:
    run('TX_BTS_2026 DiD (suspect data)', 'both_eligible', des, '2026-08-03', note='Aug-2026 weeks partly duplicated in raw feed')
    run('TX_BTS_2026 DDD (suspect data)', 'both_eligible', des, '2026-08-03', ctrl='nonseasonal_control', note='Aug-2026 weeks partly duplicated')
# ---------------- Florida back-to-school 2025 (Aug 1-31: weeks 07-28[Fri-Sun] .. 08-25) -----------
w = '2025-08-04'; aug = (0, 1, 2, 3)
for des in ['FL->CA', 'FL->TX']:
    for g in ['both_eligible', 'fl_only_tech_other', 'fl_only_ink', 'tx_only', 'bts_ineligible', 'nonseasonal_control', 'total']:
        run('FL_BTS_2025 DiD (Aug avg)', g, des, w, weeks_avg=aug)
    run('FL_BTS_2025 DDD (Aug avg)', 'fl_only_tech_other', des, w, ctrl='tx_only', weeks_avg=aug, note='FL-only-eligible tech vs TX-only-eligible paper')
    run('FL_BTS_2025 DDD (Aug avg)', 'fl_only_ink', des, w, ctrl='nonseasonal_control', weeks_avg=aug)
    run('FL_BTS_2025 DDD (Aug avg)', 'both_eligible', des, w, ctrl='bts_ineligible', weeks_avg=aug)
    run('FL_BTS_2025 DDD (Aug avg, pooled)', 'computers', des, w, ctrl='nonseasonal_control', weeks_avg=aug, pooled=True)
    run('FL_BTS_2025 DDD (Aug avg, pooled)', 'printers', des, w, ctrl='nonseasonal_control', weeks_avg=aug, pooled=True)
# FL vs TX in the Aug weeks with NO Texas holiday (08-11..08-25): clean FL-tax-free vs TX-taxed contrast
for g in ['both_eligible', 'fl_only_tech_other', 'fl_only_ink', 'tx_only', 'nonseasonal_control']:
    run('FL_BTS_2025 DiD (wks 08-11..08-25)', g, 'FL->TX', w, weeks_avg=(1, 2, 3))
run('FL_BTS_2025 DDD (wks 08-11..08-25)', 'both_eligible', 'FL->TX', w, ctrl='nonseasonal_control', weeks_avg=(1, 2, 3))
run('FL_BTS_2025 DDD (wks 08-11..08-25)', 'both_eligible', 'FL->TX', w, ctrl='tx_only', weeks_avg=(1, 2, 3), note='tx_only taxable in both states in these weeks')
# FL 2026 holiday moved to start Jul-20: first two weeks (07-20, 07-27) are clean data
for g in ['both_eligible', 'fl_only_tech_other', 'fl_only_ink', 'tx_only', 'nonseasonal_control']:
    run('FL_BTS_2026 start DiD (wks 07-20,07-27)', g, 'FL->TX', '2026-07-20', weeks_avg=(0, 1))
    run('PLACEBO FL 2025 same wks (07-21; 07-28 has Fri-Sun holiday)', g, 'FL->TX', '2025-07-21', weeks_avg=(0, 1))
# ---------------- Texas emergency-preparation (Sat-Mon Apr 26-28 2025; Apr 25-27 2026) ------------
for yr, w in [(2025, '2025-04-21'), (2026, '2026-04-20')]:
    for des in ['TX->CA', 'TX->FL']:
        for g in ['ep_std_batteries', 'ep_phone_power', 'ep_first_aid']:
            run(f'TX_EP_{yr} DiD (pooled)', g, des, w, pooled=True, weeks_avg=(0, 1))
        run(f'TX_EP_{yr} DDD (pooled)', 'ep_std_batteries', des, w, ctrl='ctl_specialty_batteries', pooled=True, weeks_avg=(0, 1))
        run(f'TX_EP_{yr} DDD (pooled)', 'ep_phone_power', des, w, ctrl='ctl_charging_cables', pooled=True, weeks_avg=(0, 1))
        run(f'TX_EP_{yr} DDD (store-level)', 'ep_std_batteries', des, w, ctrl='ctl_surge_ups', weeks_avg=(0, 1))

R = pd.DataFrame(res)
PT = pd.concat(paths)
R.to_csv(f'{OUT}/th4_estimates.csv', index=False)
PT.to_csv(f'{OUT}/th4_event_paths.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(R[['test', 'design', 'group', 'control', 'est_log', 'pct', 'se_cluster', 'se_placebo', 'z_placebo', 'p_placebo', 'n_placebo', 'pre_m4_m1', 'post_p1_p3']].round(3).to_string())
