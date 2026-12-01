"""Copy of scripts/07_product_typology.py for the 10/25/50% sensitivity check.
Only changes: threshold and output folder come from the command line; never writes into analysis/data."""
"""Step 7a: classify product introductions and exits (EDA plan v2).
Needs: products_comp.csv, sales_weekly_comp.parquet (05)
Output (analysis/data/eda):
  product_types_comp.csv      one row per products_comp product: effective dates, lifecycle, intro_type, exit_type, flags
  intro_store_first_week.csv  first sale week per intro product x store (for rollout / adoption analysis)

Effective dates: first / last sales are dragged by stragglers (a few units selling weeks after a product has
effectively left the range), which piles 'exits' up at the end of the window. So entry / exit use the first / last
week in which the product sells in >= 25% of its peak weekly store count (peak = 95th percentile of weekly stores).
Lifecycle on effective dates with the same 8-week edge buffer as products_comp.lifecycle.

Types apply only to products sold in >= MIN_STORES comp stores; others are 'below reach'. Priority order:
  Replacement = same brand + subsegment, exit within 8 weeks of the intro, median price within 0.67-1.5x.
  intro_type: dated / seasonal > replacement > recent (too early to judge reach) > limited rollout > new
  exit_type:  dated / planned > replaced > clearance > discontinued
"""
from pathlib import Path
import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "data"
EDA = Path(sys.argv[2])
EDA.mkdir(parents=True, exist_ok=True)
N_STORES = 227
W0, W1 = pd.Timestamp("2025-02-03"), pd.Timestamp("2026-10-05")
BUFFER = pd.Timedelta(weeks=8)          # same edge buffer as products_comp.lifecycle
MIN_STORES = 20                         # minimum reach to count an intro / exit (below = mostly one-off sales)
EFFECTIVE_SHARE = float(sys.argv[1])                  # effective week = sells in >= 25% of the product's peak weekly stores
PAIR_WINDOW = pd.Timedelta(weeks=8)     # replacement: same brand + subsegment exit / entry within +/- 8 weeks
PAIR_PRICE = (2 / 3, 3 / 2)             # ... and similar median price (successor / predecessor ratio)
RECENT = pd.Timedelta(weeks=16)         # intros in the last 16 weeks: reach not yet observable
LIMITED_COVERAGE = 0.5                  # intro reaching < 50% of comp stores = limited / regional rollout
CLEARANCE_DROP = 0.8                    # exit with last-8-week avg price <= 80% of earlier price = clearance
TAIL = pd.Timedelta(weeks=8)
RESET_MULT = 3                          # intro week with > 3x the median weekly intro count = range reset


def main():
    p = pd.read_csv(OUT / "products_comp.csv", encoding="utf-8-sig", parse_dates=["first_week", "last_week"])
    s = pd.read_parquet(OUT / "sales_weekly_comp.parquet",
                        columns=["week_start", "store_id", "product_id", "units", "avg_price_usd", "price_outlier"])
    s["week_start"] = pd.to_datetime(s.week_start)

    # ---- effective entry / exit dates ----
    ws = s.groupby(["product_id", "week_start"]).store_id.nunique().rename("stores").reset_index()
    ws["peak"] = ws.groupby("product_id").stores.transform(lambda x: x.quantile(0.95))
    eff = ws[ws.stores >= EFFECTIVE_SHARE * ws.peak].groupby("product_id").agg(
        eff_first_week=("week_start", "min"), eff_last_week=("week_start", "max"), peak_weekly_stores=("peak", "first"))
    p = p.merge(eff.reset_index(), on="product_id", how="left")
    del ws

    p["in_reach"] = p.n_stores >= MIN_STORES
    entered = p.eff_first_week > W0 + BUFFER
    exited = p.eff_last_week < W1 - BUFFER
    p["lifecycle_eff"] = (pd.Series(np.where(entered, "entered", "on shelf at start"), index=p.index) + " / "
                          + pd.Series(np.where(exited, "exited", "active at end"), index=p.index))  # numpy 1.x safe
    p["is_intro"] = p.in_reach & entered
    p["is_exit"] = p.in_reach & exited
    p["dated"] = p.title_year.notna()

    # ---- replacement pairs: same brand + subsegment, one enters within 8 weeks of another exiting ----
    k = ["brand", "subsegment"]
    ent = p[p.is_intro][k + ["product_id", "eff_first_week", "median_price_usd"]]
    ex = p[p.is_exit][k + ["product_id", "eff_last_week", "median_price_usd"]]
    m = ent.merge(ex, on=k, suffixes=("", "_old"))
    ratio = m.median_price_usd / m.median_price_usd_old
    m = m[(m.product_id != m.product_id_old) & ((m.eff_first_week - m.eff_last_week).abs() <= PAIR_WINDOW)
          & ratio.between(*PAIR_PRICE)]
    p["has_predecessor"] = p.product_id.isin(m.product_id)
    p["has_successor"] = p.product_id.isin(m.product_id_old)

    # ---- rollout: weeks from the product's first sale to each store's first sale ----
    si = s[s.product_id.isin(p.loc[p.is_intro, "product_id"])]
    fs = si.groupby(["product_id", "store_id"]).week_start.min().reset_index()
    fs["lag_wk"] = (fs.week_start - fs.groupby("product_id").week_start.transform("min")).dt.days // 7
    roll = fs.groupby("product_id").agg(rollout_median_lag_wk=("lag_wk", "median"),
                                        stores_within_4wk_pct=("lag_wk", lambda x: (x <= 4).mean())).reset_index()
    fs[["product_id", "store_id", "week_start"]].rename(columns={"week_start": "store_first_week"}).to_csv(
        EDA / "intro_store_first_week.csv", index=False)

    # ---- clearance: price in the 8 weeks before the effective exit vs earlier (non-outlier rows) ----
    se = s[s.product_id.isin(p.loc[p.is_exit, "product_id"]) & ~s.price_outlier]
    se = se.merge(p[["product_id", "eff_last_week"]], on="product_id")
    se = se[se.week_start <= se.eff_last_week]
    se["tail"] = se.week_start > se.eff_last_week - TAIL
    se["rev"] = se.units * se.avg_price_usd
    pr = se.groupby(["product_id", "tail"]).agg(rev=("rev", "sum"), units=("units", "sum"))
    pr = (pr.rev / pr.units).unstack()
    drop = (pr[True] / pr[False]).rename("tail_price_ratio").reset_index()
    del s, si, se

    p = p.merge(roll, on="product_id", how="left").merge(drop, on="product_id", how="left")

    # ---- types ----
    p["intro_type"] = np.select(
        [~p.in_reach, ~p.is_intro, p.dated, p.has_predecessor, p.eff_first_week > W1 - RECENT,
         p.n_stores / N_STORES < LIMITED_COVERAGE],
        ["below reach", "no intro (on shelf at start)", "dated / seasonal", "replacement",
         "recent (too early to judge)", "limited rollout"], "new")
    p["exit_type"] = np.select(
        [~p.in_reach, ~p.is_exit, p.dated, p.has_successor, p.tail_price_ratio <= CLEARANCE_DROP],
        ["below reach", "no exit (active at end)", "dated / planned", "replaced", "clearance"], "discontinued")
    p["failed_intro"] = p.is_intro & p.is_exit
    wk = p[p.is_intro].groupby("eff_first_week").size()
    reset_weeks = wk[wk > RESET_MULT * wk.median()].index
    p["intro_in_reset_week"] = p.is_intro & p.eff_first_week.isin(reset_weeks)
    p["life_weeks_eff"] = (p.eff_last_week - p.eff_first_week).dt.days // 7 + 1

    cols = ["product_id", "canonical_product_id", "segment", "subsegment", "brand", "in_reach",
            "eff_first_week", "eff_last_week", "peak_weekly_stores", "lifecycle_eff", "intro_type", "exit_type",
            "failed_intro", "intro_in_reset_week", "has_predecessor", "has_successor",
            "rollout_median_lag_wk", "stores_within_4wk_pct", "tail_price_ratio", "life_weeks_eff"]
    out = p[cols].copy()
    for c in ["stores_within_4wk_pct", "tail_price_ratio", "peak_weekly_stores"]:
        out[c] = out[c].round(3)
    out.to_csv(EDA / "product_types_comp.csv", index=False, encoding="utf-8-sig")

    r = p[p.in_reach]
    print(f"in reach (>= {MIN_STORES} stores): {len(r):,} of {len(p):,}")
    print("lifecycle (last-sale dates):\n" + r.lifecycle.value_counts().to_string())
    print("lifecycle (effective dates):\n" + r.lifecycle_eff.value_counts().to_string())
    print("intro_type:\n" + r[r.is_intro].intro_type.value_counts().to_string())
    print("exit_type:\n" + r[r.is_exit].exit_type.value_counts().to_string())
    print("exits by quarter (effective):\n" + r[r.is_exit].groupby(r.eff_last_week.dt.to_period("Q")).size().to_string())
    print(f"failed intros {p.failed_intro.sum()}, reset weeks {[d.strftime('%Y-%m-%d') for d in reset_weeks]}, "
          f"intros in reset weeks {p.intro_in_reset_week.sum()}")


if __name__ == "__main__":
    main()
