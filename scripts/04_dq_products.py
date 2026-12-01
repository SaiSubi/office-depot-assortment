"""Step 4: product data quality check, cleaning, category levels, and entry/exit censoring check.

Needs: analysis/data/products_raw.csv, stores_clean.csv (03), raw sales parquet
Output (analysis/data):
  products_clean.csv           cleaned titles/brands, L1-L4, segment, flags, lifecycle (naive vs comp-B)
  dq_product_checks.csv        check results
  brand_consolidation_map.csv  raw brand -> clean brand
  duplicate_title_products.csv product_ids sharing the same cleaned title (+ canonical id)
  category_levels_summary.csv  # products / units by L1 > L2 with proposed segment
  lifecycle_crosstab.csv       naive vs comp-store-based entry/exit classification
"""
from pathlib import Path
import html
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw data"
OUT = ROOT / "analysis" / "data"                # core analysis tables
MID = OUT / "intermediate"                      # intermediate build files
SUP = OUT / "dq_support"                        # DQ evidence and lookup tables
FULL = OUT / "full_clean"                       # cleaned full-data tables (all stores/weeks)
for d in (MID, SUP, FULL):
    d.mkdir(parents=True, exist_ok=True)

DATA_START, DATA_END = pd.Timestamp("2024-10-07"), pd.Timestamp("2026-10-11")
COMP_B_START, COMP_B_END = pd.Timestamp("2025-02-03"), pd.Timestamp("2026-10-05")
BUFFER = pd.Timedelta(weeks=8)     # sale within 8 wks of window edge => censored (on shelf / still active)
MIN_SEGMENT_PRODUCTS = 30          # L1>L2 groups smaller than this roll up to "L1 > Other"

# brand variants beyond case/punctuation, reviewed manually (sub-brands like Keurig Coffee Collective,
# Bounty Essentials, Nike 3Brand kept; different companies like Carson vs Carson Dellosa kept)
BRAND_MANUAL = {"Gorilla Glue": "Gorilla", "Dunkin' Donuts": "Dunkin'", "Mead Spiral": "Mead",
                "Sharp Calculators": "Sharp", "Monster Cable": "Monster", "Bush": "Bush Business Furniture",
                "Digital Energy World": "Digital Energy", "SentrySafe": "SentrySafe", "Sentry Safe": "SentrySafe"}
NON_MERCH_L1 = {"Services", "Print & Copy", "In Room Solutions"}   # services / custom print jobs
UNCLASSIFIED_L1 = "Product Details"                               # placeholder, no real category

checks = []


def add(check, result, note=""):
    checks.append({"check": check, "result": result, "note": note})
    print(f"{check:<58} {result}  {note}")


def clean_title(t: str) -> str:
    t = html.unescape(t)                      # &rdquo; &amp; ... -> characters
    t = re.sub(r"[®™]", "", t)      # drop (R) / TM marks
    t = re.sub(r"(\d)\?", r'\1"', t)          # 8-1/4? -> 8-1/4"  (lost inch mark)
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", t).strip()


def brand_key(b: str) -> str:
    return re.sub(r"[^a-z0-9]", "", b.lower())


def lifecycle(first, last, w0, w1):
    entry = np.where(first > w0 + BUFFER, "entered", "on shelf at start")
    exit_ = np.where(last < w1 - BUFFER, "exited", "active at end")
    return pd.Series(entry).str.cat(pd.Series(exit_), sep=" / ")


if __name__ == "__main__":
    p = pd.read_csv(MID / "products_raw.csv", dtype={"product_id": "int32"}, encoding="utf-8-sig")
    stores = pd.read_csv(FULL / "stores_clean.csv", parse_dates=["first_week", "last_week"])
    p["first_date"] = pd.to_datetime(p.first_date)
    p["last_date"] = pd.to_datetime(p.last_date)

    # ---------- missing / basic ----------
    add("rows / unique product_id", f"{len(p):,} / {p.product_id.nunique():,}")
    add("null values", int(p.isna().sum().sum()))
    add("blank strings", int((p[[c for c in p.columns if pd.api.types.is_string_dtype(p[c])]].apply(lambda c: c.str.strip() == "")).sum().sum()))
    add("unique raw titles", f"{p.title.nunique():,}")

    # ---------- titles ----------
    add("titles with (R)/TM marks", int(p.title.str.contains("[®™]").sum()), "stored correctly as unicode; stripped")
    add("titles with HTML entities (&rdquo; etc.)", int(p.title.str.contains(r"&[a-zA-Z]+;|&#\d+;").sum()), "unescaped")
    add("titles with lead/trail or double spaces",
        int(((p.title != p.title.str.strip()) | p.title.str.contains("  ")).sum()), "collapsed")
    p["title_clean"] = p.title.map(clean_title)
    p["title_has_year"] = p.title_clean.str.extract(r"\b(202[3-8])\b", expand=False)
    add("titles naming a year (dated/seasonal items)", int(p.title_has_year.notna().sum()),
        "calendars/planners -> planned exits, analyse separately")

    # ---------- brands ----------
    groups = p.groupby(p.brand.map(brand_key)).brand
    canon = groups.agg(lambda s: s.value_counts().index[0])          # most common spelling wins
    p["brand_clean"] = p.brand.map(brand_key).map(canon).replace(BRAND_MANUAL)
    bmap = (p.groupby(["brand", "brand_clean"]).size().rename("n_products").reset_index())
    bmap["changed"] = bmap.brand != bmap.brand_clean
    bmap.sort_values(["brand_clean", "brand"]).to_csv(SUP / "brand_consolidation_map.csv", index=False)
    add("raw brands / clean brands", f"{p.brand.nunique():,} / {p.brand_clean.nunique():,}",
        f"{int(bmap.changed.sum())} raw spellings merged")

    # ---------- duplicate titles = same item under several product_ids ----------
    p["dup_key"] = p.title_clean.str.lower() + "|" + p.brand_clean.str.lower()
    p["canonical_product_id"] = (p.sort_values("total_units", ascending=False)
                                 .groupby("dup_key").product_id.transform("first"))
    dup = p[p.dup_key.duplicated(keep=False)].sort_values(["dup_key", "total_units"], ascending=[True, False])
    dup[["canonical_product_id", "product_id", "title_clean", "brand_clean", "first_date", "last_date",
         "n_stores", "total_units"]].to_csv(SUP / "duplicate_title_products.csv", index=False)
    minor = dup[dup.product_id != dup.canonical_product_id]
    add("product_ids sharing a title (clean title+brand)", f"{len(dup)} ids / {dup.dup_key.nunique()} titles",
        f"secondary ids: median {minor.total_units.median():.0f} units, {minor.n_stores.median():.0f} stores "
        "-> re-listed SKUs; map to canonical id")

    # ---------- category levels ----------
    lv = p.category_path.str.split(" > ", expand=True).reindex(columns=range(4))
    lv.columns = ["cat_L1", "cat_L2", "cat_L3", "cat_L4"]
    p = pd.concat([p, lv], axis=1)
    p["cat_depth"] = lv.notna().sum(axis=1)
    add("category depth 1/2/3/4", "/".join(str(int((p.cat_depth == d).sum())) for d in [1, 2, 3, 4]),
        "L4 only on 30% -> don't segment on L4")
    add("unique L1 / L1>L2 / L1>L2>L3 / L4",
        f"{p.cat_L1.nunique()} / {p.groupby(['cat_L1', 'cat_L2']).ngroups} / "
        f"{p.groupby(['cat_L1', 'cat_L2', 'cat_L3']).ngroups} / {p.cat_L4.nunique()}")
    add("L2 names reused under different L1", ", ".join(
        k for k, v in p.dropna(subset=["cat_L2"]).groupby("cat_L2").cat_L1.nunique().items() if v > 1),
        "always key on full path, not level name")
    add(f"'{UNCLASSIFIED_L1}' placeholder category", int((p.cat_L1 == UNCLASSIFIED_L1).sum()),
        "effectively missing category")
    add("non-merchandise (Services, Print & Copy, ...)", int(p.cat_L1.isin(NON_MERCH_L1).sum()),
        "exclude from assortment entry/exit")
    p["product_scope"] = np.select([p.cat_L1 == UNCLASSIFIED_L1, p.cat_L1.isin(NON_MERCH_L1)],
                                   ["unclassified", "non-merchandise"], "merchandise")
    # filled levels: missing deeper level inherits parent so every product has L1-L3
    p["cat_L2_f"] = p.cat_L2.fillna(p.cat_L1)
    p["cat_L3_f"] = p.cat_L3.fillna(p.cat_L2_f)
    p["cat_L1_L2"] = p.cat_L1 + " > " + p.cat_L2_f
    size = p.groupby("cat_L1_L2").product_id.transform("size")
    p["segment"] = np.where(size >= MIN_SEGMENT_PRODUCTS, p.cat_L1_L2, p.cat_L1 + " > Other")
    p["subsegment"] = p.cat_L1_L2 + " > " + p.cat_L3_f
    seg = p.groupby(["cat_L1", "cat_L1_L2", "segment"]).agg(
        n_products=("product_id", "size"), total_units=("total_units", "sum"),
        n_L3=("cat_L3_f", "nunique")).reset_index().sort_values(["cat_L1", "n_products"], ascending=[True, False])
    seg.to_csv(SUP / "category_levels_summary.csv", index=False)
    add("proposed segments (L1>L2, small rolled up)", p[p.product_scope == "merchandise"].segment.nunique(),
        f"rolled-up L1>L2 groups <{MIN_SEGMENT_PRODUCTS} products")

    # ---------- entry / exit: naive vs comp-store based ----------
    comp_b = set(stores.loc[stores.comp_B_core_88wk, "store_id"])
    t = pq.read_table(RAW / "sales_weekly", columns=["week_start", "store_id", "product_id", "units"])
    s = t.to_pandas()
    s["store_id"] = s.store_id.astype("int32")
    s["product_id"] = s.product_id.astype("int32")
    s["week_start"] = pd.to_datetime(s.week_start)
    sb = s[s.store_id.isin(comp_b) & s.week_start.between(COMP_B_START, COMP_B_END)]
    pb = sb.groupby("product_id").agg(compB_first_week=("week_start", "min"),
                                      compB_last_week=("week_start", "max"),
                                      compB_weeks_sold=("week_start", "nunique"),
                                      compB_stores=("store_id", "nunique"),
                                      compB_units=("units", "sum")).reset_index()
    # first store a product sold in, to spot "entries" that are really stores joining the feed
    first_sale = s.sort_values("week_start").drop_duplicates("product_id")[["product_id", "store_id"]]
    first_sale = first_sale.merge(stores[["store_id", "entry_type", "first_week"]], on="store_id")
    del s, sb, t
    p = p.merge(pb, on="product_id", how="left").merge(
        first_sale.rename(columns={"store_id": "first_sale_store", "entry_type": "first_sale_store_entry",
                                   "first_week": "first_sale_store_first_week"}), on="product_id", how="left")

    p["lifecycle_naive"] = lifecycle(p.first_date, p.last_date, DATA_START, DATA_END).values
    has_b = p.compB_first_week.notna()
    p["lifecycle_compB"] = "not sold in comp-B stores"
    p.loc[has_b, "lifecycle_compB"] = lifecycle(p.loc[has_b, "compB_first_week"], p.loc[has_b, "compB_last_week"],
                                                COMP_B_START, COMP_B_END).values
    span = (p.compB_last_week - p.compB_first_week).dt.days // 7 + 1
    p["compB_sell_through_weeks_pct"] = (p.compB_weeks_sold / span).round(3)
    p["slow_mover"] = p.compB_sell_through_weeks_pct < 0.25
    # naive entry that happens the week its first store joins the data = feed artefact
    p["entry_is_store_feed_artifact"] = (p.lifecycle_naive.str.startswith("entered")
                                         & (p.first_date - p.first_sale_store_first_week <= pd.Timedelta(days=13)))

    merch = p[p.product_scope == "merchandise"]
    ct = pd.crosstab(merch.lifecycle_naive, merch.lifecycle_compB, margins=True)
    ct.to_csv(SUP / "lifecycle_crosstab.csv")
    print(ct)
    naive_entry = merch.lifecycle_naive.str.startswith("entered")
    naive_exit = merch.lifecycle_naive.str.endswith("exited")
    add("naive 'entered' products (merch)", int(naive_entry.sum()))
    add("  of which first sale in a store's first 2 weeks in feed", int(merch.entry_is_store_feed_artifact.sum()),
        "entry driven by store joining data, not launch")
    add("  of which on shelf at comp-B start", int((naive_entry & merch.lifecycle_compB.str.startswith("on shelf")).sum()))
    add("naive 'exited' products (merch)", int(naive_exit.sum()))
    add("  of which still active at end in comp-B stores",
        int((naive_exit & merch.lifecycle_compB.str.endswith("active at end")).sum()), "naive end-of-window rule disagrees with comp-B rule")
    add("products never sold in comp-B stores (merch)", int((merch.lifecycle_compB == "not sold in comp-B stores").sum()),
        "only seen in closed / partial-feed stores")
    add("slow movers (sold in <25% of weeks of own life, comp-B)", int(merch.slow_mover.sum()),
        "gaps look like exit+re-entry; need longer buffer or rate-based rule")
    add("products sold in <=5 stores", int((p.n_stores <= 5).sum()), "very thin; treat as tests / special orders")

    cols = ["product_id", "canonical_product_id", "title", "title_clean", "brand", "brand_clean",
            "category_path", "cat_L1", "cat_L2", "cat_L3", "cat_L4", "cat_depth", "cat_L2_f", "cat_L3_f",
            "cat_L1_L2", "segment", "subsegment", "product_scope", "title_has_year",
            "first_date", "last_date", "n_stores", "total_units",
            "compB_first_week", "compB_last_week", "compB_weeks_sold", "compB_stores", "compB_units",
            "compB_sell_through_weeks_pct", "slow_mover", "first_sale_store", "first_sale_store_entry",
            "entry_is_store_feed_artifact", "lifecycle_naive", "lifecycle_compB"]
    p[cols].to_csv(FULL / "products_clean.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(SUP / "dq_product_checks.csv", index=False)
