"""Stress test of 'clusters matter for exits, not intros' (note: Clustering evaluation, 19 Nov 2026).
Needs: comp tables (05), eda/product_types_comp.csv + intro_store_first_week.csv (07), eda/store_clusters.csv (09)
Output: analysis/output/clusters/t10_stress_test.csv, stress_test.json
Checks on the 219 clustered stores (small format excluded); 'size-adjusted' = residual on log products per store-week.
  1. exit exposure: actual vs predicted from segment mix alone (composition) vs within-segment residual
  2. new-intro sales speed in a store vs the same product's median across stores
  3. local delisting: product the chain keeps, regular seller in a store in 2025, no sales there in the last 12 weeks
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis" / "data"
OUTD = ROOT / "analysis" / "output" / "clusters"
HALF, W1 = pd.Timestamp("2025-12-29"), pd.Timestamp("2026-10-05")
ADOPT_CUTOFF = pd.Timestamp("2026-06-15")


def eta2(y, g):
    y, g = pd.Series(y, dtype=float).reset_index(drop=True), pd.Series(g).reset_index(drop=True)
    m = y.mean()
    return sum(len(v) * (v.mean() - m) ** 2 for _, v in y.groupby(g)) / ((y - m) ** 2).sum()


def main():
    pc = pd.read_csv(DATA / "products_comp.csv", encoding="utf-8-sig")
    pt = pd.read_csv(DATA / "eda" / "product_types_comp.csv", encoding="utf-8-sig", parse_dates=["eff_first_week", "eff_last_week"])
    cl = pd.read_csv(DATA / "eda" / "store_clusters.csv").set_index("store_id")
    sw = pd.read_csv(DATA / "store_week_comp.csv")
    size = np.log(sw.groupby("store_id").n_products.mean())
    s = pd.read_parquet(DATA / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "units", "revenue_usd"])
    s["week_start"] = pd.to_datetime(s.week_start)
    s = s.merge(pc[["product_id", "segment"]], on="product_id")
    main_ = cl.index[cl.cluster > 0]
    lab = cl.cluster.loc[main_]
    rows = []

    def record(check, measure, y):
        y = y.loc[main_].dropna()
        g = lab.loc[y.index]
        x = size.loc[y.index]
        resid = y - np.polyval(np.polyfit(x, y, 1), x)
        rows.append({"check": check, "measure": measure, "cluster_1": y[g == 1].mean(), "cluster_2": y[g == 2].mean(),
                     "cluster_3": y[g == 3].mean(), "eta2_raw": eta2(y, g), "eta2_size_adjusted": eta2(resid, g)})

    # 1. exit exposure decomposition
    disc = set(pt.loc[pt.exit_type == "discontinued", "product_id"])
    h1 = s[s.week_start < HALF].assign(disc=lambda d: d.product_id.isin(disc))
    tot = h1.groupby("store_id").revenue_usd.sum()
    actual = h1[h1.disc].groupby("store_id").revenue_usd.sum() / tot
    seg = h1.groupby(["store_id", "segment"]).revenue_usd.sum()
    share = seg / seg.groupby("store_id").transform("sum")
    rate = h1[h1.disc].groupby("segment").revenue_usd.sum() / h1.groupby("segment").revenue_usd.sum()
    pred = (share * share.index.get_level_values("segment").map(rate).fillna(0).values).groupby("store_id").sum()
    record("exit exposure", "actual: 2025 revenue share from later-discontinued products", actual)
    record("exit exposure", "predicted from segment mix alone", pred)
    record("exit exposure", "within-segment difference (actual - predicted)", actual - pred)
    corr = float(np.corrcoef(actual.loc[main_], pred.loc[main_])[0, 1])

    # 2. new-intro sales speed vs the product's median store
    fs = pd.read_csv(DATA / "eda" / "intro_store_first_week.csv", parse_dates=["store_first_week"])
    new = pt[(pt.intro_type == "new") & (pt.eff_first_week <= ADOPT_CUTOFF)].product_id
    x = s[s.product_id.isin(new)].groupby(["store_id", "product_id"]).units.sum().rename("units").reset_index().merge(
        fs, on=["product_id", "store_id"])
    x["rate"] = x.units / ((W1 - x.store_first_week).dt.days // 7 + 1).clip(lower=1)
    x["rel"] = x.rate / x.groupby("product_id").rate.transform("median")
    record("intro performance", "new-intro sales speed vs same product in other stores (1 = median)", x.groupby("store_id").rel.median())

    # 3. local delisting
    active = set(pt.loc[pt.lifecycle_eff.str.endswith("active at end") & pt.in_reach, "product_id"])
    a = s[s.product_id.isin(active)]
    early = a[a.week_start < HALF].groupby(["store_id", "product_id"]).week_start.nunique()
    reg = early[early >= 22].reset_index()[["store_id", "product_id"]]
    late = a[a.week_start > W1 - pd.Timedelta(weeks=12)].groupby(["store_id", "product_id"]).size().rename("late").reset_index()
    reg = reg.merge(late, on=["store_id", "product_id"], how="left")
    record("store-level exit", "local delist rate: product the chain keeps, dropped by the store", reg.late.isna().groupby(reg.store_id).mean())

    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUTD / "t10_stress_test.csv", index=False)
    (OUTD / "stress_test.json").write_text(json.dumps({"exposure_corr_actual_vs_mix": round(corr, 3),
                                                       "rows": t.round(4).to_dict(orient="records")}, indent=1))
    print(t.round(3).to_string())
    print("corr(actual, predicted from mix):", round(corr, 3))


if __name__ == "__main__":
    main()
