"""c05: recapture by category group (does ink/paper demand follow the customer more than furniture/tech?).
Same ratio DiD as c03 main spec (state far controls, pre -26..-13, post 0..25, overlap-adjusted), run on each group's
revenue; excludes 663 (Houston metro dip) and 129. Event bootstrap CI.
Output: output/c05_category.csv
"""
import numpy as np, pandas as pd
from clib import *
G = ["ink_toner", "paper", "supplies_other", "tech_other", "printers", "furniture", "breakroom_clean"]
st0, ev0, _, _ = load()
use = pd.read_csv(OUT / "c03_event_recapture.csv").event
use = [e for e in use if e not in (129, 663)]
res = []
mix = []
for g in G:
    st, ev, real, W = load(grp=[g])
    S, N = [], []
    for r in ev[ev.store_id.isin(use)].itertuples():
        out = event_calc(W, st, real, r, closed_series(r, grp=[g]))
        if out is None: continue
        s, n, _ = out; S.append(s); N += n
    S = pd.DataFrame(S); N = pd.DataFrame(N)
    for bands, lab in [(("0-5", "5-10"), "0-10"), (("0-5", "5-10", "10-20"), "0-20")]:
        f = lambda s_: sum((s_[f"R_{b}"] * s_.cf_wk).sum() for b in bands) / s_.cf_wk.sum()
        bs = [f(S.sample(len(S), replace=True, random_state=i)) for i in range(2000)]
        nb = N[N.band.isin(bands)]
        res.append(dict(group=g, bands=lab, R=f(S), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), se=np.std(bs),
                        nb_lift=nb.lift.mean(), nb_lift_se=nb.groupby("event").lift.mean().std() / np.sqrt(nb.event.nunique()),
                        closed_rev_share=S.closed_pre_rev.sum()))
        print(res[-1])
R = pd.DataFrame(res)
tot = R[R.bands == "0-20"].closed_rev_share.sum()
R["closed_rev_share"] = R.closed_rev_share / tot
R.to_csv(OUT / "c05_category.csv", index=False)
print(R.round(3).to_string(index=False))
