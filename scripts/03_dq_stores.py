"""Step 3: store data quality check + comparable-store (comp) sets.

Needs: analysis/data/stores_raw.csv, store_week_panel.csv (from 02_dq_sales.py)
Output (analysis/data):
  stores_clean.csv            cleaned stores with cohort, tracking, gap, wind-down and comp flags
  dq_store_checks.csv         check results
  store_week_comp_flags.csv   store x week grid (all 105 weeks) with active / comp / YoY-comp flags
  comp_set_summary.csv        # stores and weeks per comp set
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "data"                # core analysis tables
MID = OUT / "intermediate"                      # intermediate build files
SUP = OUT / "dq_support"                        # DQ evidence and lookup tables
FULL = OUT / "full_clean"                       # cleaned full-data tables (all stores/weeks)
for d in (MID, SUP, FULL):
    d.mkdir(parents=True, exist_ok=True)

DATA_START, DATA_END = pd.Timestamp("2024-10-07"), pd.Timestamp("2026-10-11")
WEEKS = pd.date_range(DATA_START, "2026-10-05", freq="W-MON")
RAMP_WEEKS = 4        # skip a store's first full weeks (partial-week / onboarding effect)
WINDDOWN_WEEKS = 8    # weeks before a closure treated as wind-down (liquidation, thinning range)

# city name standardisation (USPS-preferred names)
CITY_FIX = {"SUGARLAND": "SUGAR LAND", "S.ARLINGTON": "ARLINGTON",
            "HALLANDALE": "HALLANDALE BEACH", "ST AUGUSTINE": "SAINT AUGUSTINE",
            "ST PETERSBURG": "SAINT PETERSBURG"}
# Los Angeles neighbourhoods reported as city: kept, but mapped to a metro city for grouping
LA_NEIGHBOURHOODS = {"NORTHRIDGE", "TARZANA", "SYLMAR", "WOODLAND HILLS", "SAN PEDRO"}

checks = []


def add(check, result, note=""):
    checks.append({"check": check, "result": result, "note": note})
    print(f"{check:<55} {result}  {note}")


def winddown_weeks(x: pd.DataFrame) -> int:
    """Trailing weeks before closure with volume < 50% of the store's median week."""
    med = x.units.median()
    n = 0
    for u in x.sort_values("week_start").units.values[::-1]:
        if u >= 0.5 * med:
            break
        n += 1
    return n


if __name__ == "__main__":
    st = pd.read_csv(MID / "stores_raw.csv", dtype={"zip": str})
    sw = pd.read_csv(MID / "store_week_panel.csv", parse_dates=["week_start"])
    st["first_date"] = pd.to_datetime(st.first_date)
    st["last_date"] = pd.to_datetime(st.last_date)

    # ---- basic field checks ----
    add("rows / unique store_id", f"{len(st)} / {st.store_id.nunique()}")
    add("missing values", int(st.isna().sum().sum()))
    add("states", ", ".join(f"{k}={v}" for k, v in st.state.value_counts().items()), "all valid 2-letter codes")
    add("zip not 5 digits", int((~st.zip.str.fullmatch(r"\d{5}")).sum()))
    add("zip shared by 2 stores", int(st.zip.duplicated(keep=False).sum()),
        "distinct lat/lng -> separate stores, not duplicates")
    bounds = {"CA": (32.5, 42.0, -124.5, -114.1), "FL": (24.4, 31.0, -87.7, -80.0),
              "TX": (25.8, 36.5, -106.7, -93.5)}
    bad_geo = st.apply(lambda r: not (bounds[r.state][0] <= r.lat <= bounds[r.state][1]
                                      and bounds[r.state][2] <= r.lng <= bounds[r.state][3]), axis=1)
    add("lat/lng outside state bounding box", int(bad_geo.sum()))
    add("city names needing standardisation", int(st.city.isin(CITY_FIX).sum()), str(CITY_FIX))
    st["city_clean"] = st.city.replace(CITY_FIX)
    st["city_metro"] = np.where(st.city_clean.isin(LA_NEIGHBOURHOODS), "LOS ANGELES", st.city_clean)
    st["city_state"] = st.city_clean.str.title() + ", " + st.state

    # ---- tracking window from sales ----
    g = sw.groupby("store_id").agg(first_week=("week_start", "min"), last_week=("week_start", "max"),
                                   weeks_with_sales=("week_start", "nunique"),
                                   median_week_units=("units", "median")).reset_index()
    st = st.merge(g, on="store_id", how="left")
    st["weeks_in_window"] = (st.last_week - st.first_week).dt.days // 7 + 1
    st["gap_weeks"] = st.weeks_in_window - st.weeks_with_sales
    st["calendar_days"] = (st.last_date - st.first_date).dt.days + 1
    st["days_without_sales"] = st.calendar_days - st.days_observed
    add("days_observed < calendar span (days w/o any sale)", int((st.days_without_sales > 0).sum()),
        "days_observed = days with >=1 sale")
    add("stores with whole weeks missing inside window", int((st.gap_weeks > 0).sum()),
        f"{int((st.gap_weeks >= 19).sum())} CA stores missing 2025-12-08..2026-04-13+ (feed outage)")

    # cohort: when the store enters the data. 2024-10-07 = start of data (left-censored),
    # 2025-01-28 = feed expansion to CA/FL/most TX (not real openings)
    st["entry_type"] = np.select(
        [st.first_date == DATA_START, st.first_date == pd.Timestamp("2025-01-28")],
        ["at data start (2024-10-07)", "feed expansion (2025-01-28)"], "later entry")
    st["closed_in_period"] = st.last_date < pd.Timestamp("2026-10-01")
    st["exit_type"] = np.where(st.last_date >= DATA_END, "open at data end",
                               np.where(st.closed_in_period, "closed", "near end (<2 wks)"))
    add("store entry cohorts", "; ".join(f"{k}={v}" for k, v in st.entry_type.value_counts().items()))
    add("stores closed before data end", int(st.closed_in_period.sum()))

    # ramp check for later entrants: weeks 2-4 vs weeks 5-12 volume (new store ramps; feed addition doesn't)
    sw = sw.merge(st[["store_id", "first_week"]], on="store_id")
    sw["week_no"] = (sw.week_start - sw.first_week).dt.days // 7 + 1
    early = sw[sw.week_no.between(2, 4)].groupby("store_id").units.mean()
    later = sw[sw.week_no.between(5, 12)].groupby("store_id").units.mean()
    st["ramp_ratio_wk2_4_vs_5_12"] = st.store_id.map(early / later).round(2)

    wd = sw.groupby("store_id")[["week_start", "units"]].apply(winddown_weeks)
    st["winddown_weeks_low_volume"] = np.where(st.closed_in_period, st.store_id.map(wd), 0)
    add("closed stores with low-volume tail weeks", int((st.winddown_weeks_low_volume > 0).sum()),
        "range thins before closure -> looks like product exits")

    # ---- store x week grid with comp flags ----
    grid = pd.MultiIndex.from_product([st.store_id, WEEKS], names=["store_id", "week_start"]).to_frame(index=False)
    grid = grid.merge(sw[["store_id", "week_start", "units", "revenue_usd", "n_products"]],
                      on=["store_id", "week_start"], how="left")
    grid = grid.merge(st[["store_id", "state", "first_week", "last_week", "closed_in_period"]], on="store_id")
    grid["has_sales"] = grid.units.notna()
    grid["in_window"] = grid.week_start.between(grid.first_week, grid.last_week)
    # first week is partial when a store enters mid-week; skip it plus RAMP_WEEKS-1 more
    grid["ramp"] = grid.week_start < grid.first_week + pd.Timedelta(weeks=RAMP_WEEKS)
    grid["winddown"] = grid.closed_in_period & (
        grid.week_start > grid.last_week - pd.Timedelta(weeks=WINDDOWN_WEEKS))
    grid["last_partial"] = grid.week_start == grid.last_week
    # dynamic comp: store is trackable this week (exclude ramp, wind-down, gaps, partial weeks)
    grid["comp_dynamic"] = grid.in_window & grid.has_sales & ~grid.ramp & ~grid.winddown & ~grid.last_partial
    lag = grid[["store_id", "week_start", "comp_dynamic"]].copy()
    lag["week_start"] += pd.Timedelta(weeks=52)
    grid = grid.merge(lag.rename(columns={"comp_dynamic": "comp_dynamic_ly"}),
                      on=["store_id", "week_start"], how="left")
    grid["comp_yoy"] = grid.comp_dynamic & grid.comp_dynamic_ly.astype("boolean").fillna(False).astype(bool)

    # ---- fixed comp sets ----
    clean_store = st.gap_weeks.eq(0) & st.exit_type.eq("open at data end")
    # Set A: full 105-week history (TX only) - supports YoY / seasonality
    st["comp_A_full_105wk"] = clean_store & (st.first_date == DATA_START)
    # Set B: all 3 states, common window 2025-02-03 .. 2026-10-05 (88 full weeks)
    st["comp_B_core_88wk"] = clean_store & (st.first_date <= pd.Timestamp("2025-01-28"))
    st["comp_set"] = np.select([st.comp_A_full_105wk, st.comp_B_core_88wk], ["A+B", "B"], "non-comp")
    grid = grid.merge(st[["store_id", "comp_A_full_105wk", "comp_B_core_88wk"]], on="store_id")
    grid["comp_B_window"] = grid.comp_B_core_88wk & grid.week_start.between("2025-02-03", "2026-10-05")
    grid["comp_A_window"] = grid.comp_A_full_105wk

    total_units = grid.units.sum()
    summ = []
    for name, sel, w0, w1 in [("A: full history (TX)", st.comp_A_full_105wk, "2024-10-07", "2026-10-05"),
                              ("B: core, all states", st.comp_B_core_88wk, "2025-02-03", "2026-10-05")]:
        sub = st[sel]
        in_set = grid.store_id.isin(sub.store_id) & grid.week_start.between(w0, w1)
        summ.append({"comp_set": name, "n_stores": len(sub),
                     **{f"n_{s}": int((sub.state == s).sum()) for s in ["CA", "FL", "TX"]},
                     "week_from": w0, "week_to": w1,
                     "n_weeks": len(pd.date_range(w0, w1, freq="W-MON")),
                     "share_of_total_units": round(grid[in_set].units.sum() / total_units, 3)})
    for name, flag in [("Dynamic (store-week)", "comp_dynamic"), ("Dynamic YoY (store-week)", "comp_yoy")]:
        dyn = grid[grid[flag]]
        summ.append({"comp_set": name, "n_stores": dyn.store_id.nunique(),
                     **{f"n_{s}": dyn[dyn.state == s].store_id.nunique() for s in ["CA", "FL", "TX"]},
                     "week_from": str(dyn.week_start.min().date()), "week_to": str(dyn.week_start.max().date()),
                     "n_weeks": dyn.week_start.nunique(),
                     "share_of_total_units": round(dyn.units.sum() / total_units, 3)})
    summ = pd.DataFrame(summ)
    print(summ.to_string(index=False))
    for r in summ.itertuples():
        add(f"comp set {r.comp_set}", f"{r.n_stores} stores, {r.n_weeks} weeks",
            f"{r.share_of_total_units:.0%} of units")

    cols = ["store_id", "city", "city_clean", "city_metro", "city_state", "state", "zip", "lat", "lng",
            "first_date", "last_date", "days_observed", "calendar_days", "days_without_sales",
            "first_week", "last_week", "weeks_in_window", "weeks_with_sales", "gap_weeks",
            "median_week_units", "entry_type", "exit_type", "closed_in_period",
            "ramp_ratio_wk2_4_vs_5_12", "winddown_weeks_low_volume",
            "comp_A_full_105wk", "comp_B_core_88wk", "comp_set"]
    st[cols].to_csv(FULL / "stores_clean.csv", index=False)
    grid[["store_id", "state", "week_start", "has_sales", "units", "revenue_usd", "n_products",
          "in_window", "ramp", "winddown", "comp_dynamic", "comp_yoy", "comp_A_window",
          "comp_B_window"]].to_csv(FULL / "store_week_comp_flags.csv", index=False)
    summ.to_csv(SUP / "comp_set_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(SUP / "dq_store_checks.csv", index=False)
    print(st[st.entry_type == "later entry"][["store_id", "city_clean", "state", "first_date", "last_date",
                                               "ramp_ratio_wk2_4_vs_5_12"]].to_string(index=False))
    print(st[st.closed_in_period][["store_id", "last_date", "winddown_weeks_low_volume"]]
          .sort_values("last_date").to_string(index=False))
