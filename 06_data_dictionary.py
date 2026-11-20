"""Step 6: data dictionary for the Set B comp tables (one tab per table).
Needs: products_comp.csv, stores_comp.csv, store_week_comp.csv, sales_weekly_comp.parquet (05)
Output: analysis/data/data_dictionary_comp.xlsx
Field profile columns (type, non-null, distinct, min, max, example) are computed from the data at build time.
"""
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "data"

RAW, CLEAN, COMP = "Raw", "Cleaned from raw", "Computed"

# field: (source type, origin, description, logic / assumptions)
PRODUCTS = {
    "product_id": (RAW, "products.product_id", "Product identifier (SKU id)", "Integer. One row per product_id."),
    "canonical_product_id": (COMP, "products.title + brand", "Id of the main listing when the same item appears under several product_ids",
                             "Products with identical cleaned title + cleaned brand (case-insensitive) are treated as one item re-listed under new ids; "
                             "the id with the most total units (full data) is canonical. 66 titles / 132 ids affected; all others map to themselves. "
                             "Group by this field when counting distinct items, otherwise a re-listing looks like an exit + entry."),
    "title": (CLEAN, "products.title", "Product title, cleaned",
              "HTML entities unescaped (&rdquo; -> \"), (R)/TM marks removed, lost inch marks restored (8-1/4? -> 8-1/4\"), "
              "curly quotes straightened, whitespace collapsed."),
    "brand": (CLEAN, "products.brand", "Brand, consolidated",
              "Spelling variants differing only in case/punctuation merged to the most common spelling; 9 manual merges "
              "(e.g. Gorilla Glue -> Gorilla, Sentry Safe -> SentrySafe). Sub-brands kept separate. Map in dq_support/brand_consolidation_map.csv."),
    "cat_L1": (CLEAN, "products.category_path", "Category level 1 (department)", "First element of category_path split on ' > '."),
    "segment": (COMP, "products.category_path", "Category level 1 > level 2: main segment for EDA and clustering",
                "L1 > L2 (missing L2 filled with L1). Groups with fewer than 30 products (all products, full catalog) rolled up to 'L1 > Other'."),
    "subsegment": (COMP, "products.category_path", "Category L1 > L2 > L3: substitute-product comparison level",
                   "Missing L2/L3 filled with the parent level, so every product has 3 levels. Not rolled up. L4 not used (exists for only 30% of products)."),
    "title_year": (COMP, "products.title", "Year named in the title (2023-2028), blank if none",
                   "Regex on the cleaned title. Marks dated items (calendars, planners) whose exits are planned: analyse separately."),
    "first_week": (COMP, "sales_weekly", "First Set B week with a sale (Monday week start)",
                   "Earliest week_start with units > 0 in Set B stores between 2025-02-03 and 2026-10-05. Observed first sale, not a launch date."),
    "last_week": (COMP, "sales_weekly", "Last Set B week with a sale (Monday week start)",
                  "Latest week_start with a sale in Set B. Observed last sale, not a delist date."),
    "weeks_sold": (COMP, "sales_weekly", "Number of Set B weeks with at least one sale (any store)", "Out of 88 possible weeks."),
    "n_stores": (COMP, "sales_weekly", "Number of Set B stores that sold the product at least once", "Out of 227 stores. Not a weekly distribution measure."),
    "units": (COMP, "sales_weekly.units", "Total Set B units", "Sum of units across Set B stores and weeks. Reconciles exactly with products_clean.compB_units."),
    "sell_through_weeks_pct": (COMP, "sales_weekly", "Share of weeks in the product's own Set B life with a sale",
                               "weeks_sold / (weeks from first_week to last_week inclusive). 1.0 = sold every week of its life. Fraction, not %."),
    "slow_mover": (COMP, "sales_weekly", "True if sell_through_weeks_pct < 0.25", "Threshold 25% is an analyst choice (script 04)."),
    "lifecycle": (COMP, "sales_weekly", "Entry / exit status inside the Set B window",
                  "Entry: 'entered' if first_week > 2025-02-03 + 8 weeks, else 'on shelf at start'. Exit: 'exited' if last_week < 2026-10-05 - 8 weeks, "
                  "else 'active at end'. The 8-week buffer treats sales near the window edges as censored. Based on first/last sale only, "
                  "so one-off sales count as 'entered / exited': combine with n_stores / weeks_sold thresholds."),
    "revenue_usd": (COMP, "sales_weekly.revenue_usd", "Total Set B revenue (USD)", "Sum of revenue across Set B stores and weeks, including price_outlier rows."),
    "median_price_usd": (COMP, "sales_weekly.avg_price_usd", "Median weekly selling price in Set B (USD)",
                         "Median of row-level avg_price_usd (product x store x week), unweighted, excluding price_outlier rows. "
                         "Blank for 1 product whose rows are all outliers."),
}
STORES = {
    "store_id": (RAW, "stores.store_id", "Store identifier", "Integer. One row per store; 227 Set B stores."),
    "city": (CLEAN, "stores.city", "City, standardised (upper case)",
             "USPS-preferred names: SUGARLAND -> SUGAR LAND, S.ARLINGTON -> ARLINGTON, HALLANDALE -> HALLANDALE BEACH, "
             "ST AUGUSTINE / ST PETERSBURG -> SAINT ...; all other values as raw."),
    "city_metro": (COMP, "stores.city", "City for grouping",
                   "As city, but LA neighbourhoods (Northridge, Tarzana, Sylmar, Woodland Hills, San Pedro) mapped to LOS ANGELES."),
    "city_state": (COMP, "stores.city + state", "Display label 'City, ST'", "Title-case city + ', ' + state."),
    "state": (RAW, "stores.state", "State (CA / FL / TX)", "All values valid."),
    "zip": (RAW, "stores.zip", "5-digit ZIP code", "Stored as text to keep leading zeros. 10 stores share 5 zips but are distinct (different coordinates)."),
    "lat": (RAW, "stores.lat", "Latitude", "All inside the store's state."),
    "lng": (RAW, "stores.lng", "Longitude", "All inside the store's state."),
    "cohort": (COMP, "stores.first_date", "When the store entered the data feed",
               "'TX original (2024-10-07)' = in data from start (41); 'feed expansion (2025-01-28)' = joined with the CA/FL/TX expansion (186). "
               "Feed additions, not new openings (sales at full volume from week 2)."),
    "in_set_A": (COMP, "stores.first_date + sales", "True if the store is also in comp Set A (full 105-week history)",
                 "Set A = open at data end, no missing weeks, in data from 2024-10-07. Use these 41 TX stores for seasonality / YoY beyond the Set B window "
                 "(needs full_clean tables or raw parquet for pre-2025-02-03 weeks)."),
}
STORE_WEEK = {
    "store_id": (RAW, "sales_weekly.store_id", "Store identifier", "Key with week_start. 227 stores x 88 weeks = 19,976 rows, no gaps."),
    "state": (RAW, "stores.state", "State", "Copied from stores for convenience."),
    "week_start": (RAW, "sales_weekly.week_start", "Week start date (Monday)", "Set B window: 2025-02-03 to 2026-10-05."),
    "units": (COMP, "sales_weekly.units", "Total units sold in the store-week", "Sum over merchandise products in products_comp only (97.5% of all-product units)."),
    "revenue_usd": (COMP, "sales_weekly.revenue_usd", "Total revenue in the store-week (USD)", "Same product scope as units; includes price_outlier rows."),
    "n_products": (COMP, "sales_weekly.product_id", "Number of distinct product_ids sold in the store-week",
                   "Count of product_id (not canonical_product_id) with a sale. Proxy for active range."),
    "yoy_comparable": (COMP, "sales_weekly + stores", "True if the store-week can be compared with the same week 52 weeks earlier",
                       "Both this week and the week 52 weeks earlier are 'trackable': store in feed, has sales, past its first 4 weeks in the feed, "
                       "not in the 8 weeks before a closure, not the store's last (partial) week. 7,920 of 19,976 store-weeks."),
}
SALES = {
    "week_start": (RAW, "sales_weekly.week_start", "Week start date (Monday)", "Set B window only: 2025-02-03 to 2026-10-05."),
    "store_id": (RAW, "sales_weekly.store_id", "Store identifier", "Converted to integer. Set B stores only."),
    "product_id": (RAW, "sales_weekly.product_id", "Product identifier", "Converted to integer. Products in products_comp only (merchandise)."),
    "units": (RAW, "sales_weekly.units", "Units sold in the product-store-week", "Always >= 1: weeks with no sale are absent, not zero. 67% of rows are 1 unit."),
    "revenue_usd": (RAW, "sales_weekly.revenue_usd", "Revenue (USD)", "= units x avg_price_usd on every row (checked)."),
    "avg_price_usd": (RAW, "sales_weekly.avg_price_usd", "Average selling price in the week (USD)", "Net of whatever discounts the source applies; a 1-unit row is a single transaction price."),
    "days_with_sales": (RAW, "sales_weekly.days_with_sales", "Days in the week with at least one sale (1-7)", "As delivered in the raw data."),
    "price_outlier": (COMP, "sales_weekly.avg_price_usd", "True if avg_price_usd is > 5x or < 0.2x the product's median price",
                      "Median is over all rows of the product in the full data (all stores and weeks). Possible clearance or price error. "
                      "Keep in volume and revenue totals; exclude from price / elasticity work. 75,841 rows."),
}

TABLES = [
    ("products_comp", "products_comp.csv", PRODUCTS,
     "One row per merchandise product sold in Set B (19,055). Excludes 320 unclassified ('Product Details'), "
     "94 non-merchandise (Services, Print & Copy, In Room Solutions) and 454 products never sold in Set B."),
    ("stores_comp", "stores_comp.csv", STORES,
     "One row per Set B store (227): open at data end, no missing weeks, in the feed by 2025-01-28."),
    ("store_week_comp", "store_week_comp.csv", STORE_WEEK,
     "One row per Set B store x week (19,976). Totals recomputed from sales_weekly_comp."),
    ("sales_weekly_comp", "sales_weekly_comp.parquet", SALES,
     "One row per product x store x week with a sale, Set B only (25.5M rows). Combines all 30 raw sales_weekly parquet files."),
]

# script, role, what it does, reads, writes, approx run time
SCRIPTS = [
    ("01_combine_parquet.py", "Build", "Combines the products and stores parquet files into CSV. Sales stay in parquet (30.1M rows).",
     r"raw data\products, raw data\stores", r"intermediate\products_raw.csv, intermediate\stores_raw.csv", "seconds"),
    ("02_dq_sales.py", "Check + build", "Sales checks (nulls, duplicate keys, week continuity, revenue = units x price, id matches). "
     "Builds store-week totals and flags price outliers (> 5x or < 0.2x product median).",
     r"raw sales parquet, intermediate\*_raw.csv",
     r"full_clean\price_outliers.csv; intermediate\store_week_panel / product_sales_summary / sales_week_summary; dq_support\dq_sales_checks.csv",
     "~1 min"),
    ("03_dq_stores.py", "Check + build", "Store checks (city/state/zip, gaps, closures, wind-down). Cleans city names, "
     "assigns cohorts, defines comp Set A, Set B and the dynamic / YoY store-week flags.",
     r"intermediate\stores_raw.csv, intermediate\store_week_panel.csv",
     r"full_clean\stores_clean.csv, full_clean\store_week_comp_flags.csv; dq_support\comp_set_summary.csv, dq_store_checks.csv",
     "seconds"),
    ("04_dq_products.py", "Check + build", "Product checks. Cleans titles, consolidates brands, adds canonical_product_id, splits category "
     "levels, builds segments, computes Set B first/last week, weeks sold, stores, units, sell-through and lifecycle.",
     r"intermediate\products_raw.csv, full_clean\stores_clean.csv, raw sales parquet",
     r"full_clean\products_clean.csv; dq_support\brand_consolidation_map, duplicate_title_products, category_levels_summary, "
     r"lifecycle_crosstab, dq_product_checks", "~1 min"),
    ("05_build_comp_tables.py", "Build", "Filters to Set B stores, weeks and merchandise products; keeps analysis fields, drops compB_ prefix; "
     "adds revenue, median price and price_outlier flag; recomputes store-week totals. Checks units reconcile with products_clean.",
     r"full_clean\*.csv, raw sales parquet",
     "products_comp.csv, stores_comp.csv, store_week_comp.csv, sales_weekly_comp.parquet", "~1 min"),
    ("06_data_dictionary.py", "Document", "Writes this workbook; field profiles are computed from the comp tables. "
     "Stops if a table's columns no longer match the dictionary.", "the four *_comp tables", "data_dictionary_comp.xlsx", "~1 min"),
]

HEAD = ["Field", "Source type", "Raw origin", "Description", "Logic / assumptions", "Data type",
        "Non-null", "Distinct", "Min", "Max", "Example"]
WIDTHS = [24, 16, 26, 42, 70, 11, 11, 10, 14, 14, 30]
FILL = {RAW: "E2EFDA", CLEAN: "FFF2CC", COMP: "DDEBF7"}
F = "Arial"
thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)


def fmt(v):
    if pd.isna(v):
        return ""
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, float):
        return round(v, 4)
    if hasattr(v, "item"):
        return v.item()
    return v


def profile(s: pd.Series):
    nn = s.dropna()
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    dated = pd.api.types.is_datetime64_any_dtype(s)
    kind = "boolean" if pd.api.types.is_bool_dtype(s) else "date" if dated else \
        "integer" if pd.api.types.is_integer_dtype(s) else "decimal" if numeric else "text"
    lo = hi = ""
    if (numeric or dated) and len(nn):
        lo, hi = fmt(nn.min()), fmt(nn.max())
    ex = fmt(nn.iloc[len(nn) // 3]) if len(nn) else ""
    if isinstance(ex, str) and len(ex) > 60:
        ex = ex[:57] + "..."
    return kind, int(s.notna().sum()), int(nn.nunique()), lo, hi, ex


def load(fname):
    if fname.endswith(".parquet"):
        return pd.read_parquet(OUT / fname)
    df = pd.read_csv(OUT / fname, encoding="utf-8-sig", dtype={"zip": str})
    for c in ["first_week", "last_week", "week_start"]:
        if c in df:
            df[c] = pd.to_datetime(df[c])
    if "title_year" in df:
        df["title_year"] = df.title_year.astype("Int64")
    return df


def main():
    wb = Workbook()
    ov = wb.active
    ov.title = "README"
    rows = [
        ("Data dictionary: comp Set B tables", None),
        ("Location", r"analysis\data (built by analysis\scripts\05_build_comp_tables.py; this file by 06_data_dictionary.py)"),
        ("Comp Set B", "227 stores (CA 51, FL 81, TX 95) that are open at data end, have no missing weeks and were in the feed by 2025-01-28; "
                       "88 weeks 2025-02-03 to 2026-10-05; 85% of all units. All metrics in these tables are Set B only."),
        ("Raw data", r"raw data\products, raw data\stores, raw data\sales_weekly (30 parquet files, 30.1M rows, 2024-10-07 to 2026-10-11)."),
        ("Week", "Monday week start. Sales rows exist only for weeks with a sale: no zero rows, so absence = 0 units."),
        ("Dates", "first_week / last_week are first and last observed sales in Set B, not launch or delist dates."),
        ("Join keys", "sales_weekly_comp -> products_comp on product_id; -> stores_comp on store_id; -> store_week_comp on store_id + week_start."),
        ("Analyst choices", "8-week edge buffer for entry/exit; slow mover < 25% sell-through weeks; segment roll-up < 30 products; "
                            "price outlier > 5x or < 0.2x product median; first 4 weeks in feed = ramp (excluded only from yoy_comparable)."),
        ("Profile columns", "Data type, Non-null, Distinct, Min, Max and Example are computed from the data when this file is built."),
        ("Source type legend", None),
        (RAW, "Taken as-is from the raw data (type conversion only)."),
        (CLEAN, "Raw value with cleaning rules applied (standardised, same meaning)."),
        (COMP, "Derived by the scripts from one or more raw fields."),
        ("Tables", None),
    ]
    for name, fname, _, note in TABLES:
        rows.append((name, f"{fname}: {note}"))
    for i, (k, v) in enumerate(rows, 1):
        a, b = ov.cell(i, 1, k), ov.cell(i, 2, v)
        a.font = Font(name=F, bold=True, size=14 if i == 1 else 10)
        b.font = Font(name=F, size=10)
        b.alignment = Alignment(wrap_text=True, vertical="top")
        a.alignment = Alignment(vertical="top")
        if k in FILL:
            a.fill = PatternFill("solid", fgColor=FILL[k])
        if v is None and i > 1:
            a.font = Font(name=F, bold=True, size=11)
    ov.column_dimensions["A"].width = 22
    ov.column_dimensions["B"].width = 120

    # ---- script pipeline ----
    sc = wb.create_sheet("Scripts")
    sc.cell(1, 1, r"Processing pipeline (analysis\scripts): run 01 to 06 in order").font = Font(name=F, bold=True, size=12)
    sc.cell(2, 1, "02-04 are quality checks AND build steps: their outputs feed 05, so none can be skipped on a rebuild.").font = \
        Font(name=F, size=10, italic=True)
    shead = ["Script", "Role", "What it does", "Reads", "Writes", "Run time"]
    for j, h in enumerate(shead, 1):
        c = sc.cell(4, j, h)
        c.font = Font(name=F, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="44546A")
        c.border = BOX
    for i, row in enumerate(SCRIPTS, 5):
        for j, v in enumerate(row, 1):
            c = sc.cell(i, j, v)
            c.font = Font(name=F, size=10, bold=(j == 1))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BOX
    for j, w in enumerate([26, 18, 60, 42, 46, 10], 1):
        sc.column_dimensions[get_column_letter(j)].width = w
    sc.freeze_panes = "B5"

    for name, fname, fields, note in TABLES:
        df = load(fname)
        assert list(df.columns) == list(fields), (name, list(df.columns))
        ws = wb.create_sheet(name)
        ws.cell(1, 1, f"{fname}").font = Font(name=F, bold=True, size=12)
        ws.cell(2, 1, f"{note}  Rows: {len(df):,}. Fields: {len(df.columns)}.").font = Font(name=F, size=10, italic=True)
        for j, h in enumerate(HEAD, 1):
            c = ws.cell(4, j, h)
            c.font = Font(name=F, bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="44546A")
            c.alignment = Alignment(wrap_text=True, vertical="center")
            c.border = BOX
        for i, (col, (src, origin, desc, logic)) in enumerate(fields.items(), 5):
            vals = [col, src, origin, desc, logic, *profile(df[col])]
            for j, v in enumerate(vals, 1):
                c = ws.cell(i, j, v)
                c.font = Font(name=F, size=10, bold=(j == 1))
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = BOX
                if j == 2:
                    c.fill = PatternFill("solid", fgColor=FILL[src])
                if j in (7, 8) and isinstance(v, int):
                    c.number_format = "#,##0"
        for j, w in enumerate(WIDTHS, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = "B5"
        ws.auto_filter.ref = f"A4:{get_column_letter(len(HEAD))}{4 + len(fields)}"
        del df

    wb.save(OUT / "data_dictionary_comp.xlsx")
    print("saved", OUT / "data_dictionary_comp.xlsx")


if __name__ == "__main__":
    main()
