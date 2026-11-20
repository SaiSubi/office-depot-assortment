"""Steps 2-7b of EDA plan v2: overview, states, map, category mix, trends, product lifecycle by type.
Needs: *_comp tables (05), product_types_comp.csv + intro_store_first_week.csv (07), full_clean tables (03-04)
Output: analysis/output/eda/  figures (png) + tables (csv) + eda_numbers.json (headline numbers for the write-up)
Months: weeks assigned by week_start; Feb 2025 - Sep 2026 (20 full months), the single Oct 2026 week dropped.
Monthly values are normalised to a 4.35-week month (weekly average x 52/12), since months hold 4 or 5 Monday weeks.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from viz_style import (plt, SERIES, STATE_COLOR, SEQ, DIV_LO, DIV_MID, DIV_HI, OTHER, INK, INK2, MUTED, GRID,
                       subtitle, source, fig_title)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis" / "data"
FULL = DATA / "full_clean"
FIG = ROOT / "analysis" / "output" / "eda"
FIG.mkdir(parents=True, exist_ok=True)
LAST_MONTH = pd.Period("2026-09", "M")
OWN_BRAND = "Office Depot"
WEEKS_PER_MONTH = 52 / 12
NUM = {}
INTRO_TYPES = ["new", "replacement", "limited rollout", "dated / seasonal"]
RECENT = "recent (too early to judge)"
EXIT_TYPES = ["discontinued", "replaced", "clearance", "dated / planned"]
TYPE_COLOR = dict(zip(INTRO_TYPES, SERIES[:4])) | dict(zip(EXIT_TYPES, SERIES[:4]))
money = FuncFormatter(lambda v, _: f"${v / 1e3:,.0f}k")


def store_month(sw, keys=("store_id", "month")):
    """Store x month units / revenue, normalised to a 4.35-week month."""
    sm = sw.groupby(list(keys)).agg(units=("units", "sum"), revenue=("revenue_usd", "sum"),
                                    weeks=("week_start", "nunique")).reset_index()
    sm["units"] = sm.units / sm.weeks * WEEKS_PER_MONTH
    sm["revenue"] = sm.revenue / sm.weeks * WEEKS_PER_MONTH
    return sm


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def title(ax, t, sub=None):
    ax.set_title(t, pad=22 if sub else 8)
    if sub:
        subtitle(ax, sub)


def load():
    pc = pd.read_csv(DATA / "products_comp.csv", encoding="utf-8-sig", parse_dates=["first_week", "last_week"])
    pt = pd.read_csv(DATA / "eda" / "product_types_comp.csv", encoding="utf-8-sig")
    st = pd.read_csv(DATA / "stores_comp.csv", dtype={"zip": str})
    sw = pd.read_csv(DATA / "store_week_comp.csv", parse_dates=["week_start"])
    s = pd.read_parquet(DATA / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "revenue_usd", "units"])
    s["week_start"] = pd.to_datetime(s.week_start)
    s["month"] = s.week_start.dt.to_period("M")
    s = s[s.month <= LAST_MONTH]
    s = s.merge(pc[["product_id", "cat_L1", "segment", "brand"]], on="product_id")
    sw["month"] = sw.week_start.dt.to_period("M")
    sw = sw[sw.month <= LAST_MONTH]
    return pc, pt, st, sw, s


# ---------------------------------------------------------------- 2. overview
def overview(pc, st, sw):
    pf = pd.read_csv(FULL / "products_clean.csv", encoding="utf-8-sig")
    fl = pd.read_csv(FULL / "store_week_comp_flags.csv", parse_dates=["week_start"])
    fa = fl[fl.has_sales]
    full_units = fa.units.sum()
    swc = pd.read_csv(DATA / "store_week_comp.csv")
    rows = {
        "Stores": (fa.store_id.nunique(), len(st)),
        "Weeks": (fa.week_start.nunique(), swc.week_start.nunique()),
        "Products sold": (len(pf), len(pc)),
        "Units (M)": (full_units / 1e6, swc.units.sum() / 1e6),
        "Revenue ($M)": (fa.revenue_usd.sum() / 1e6, swc.revenue_usd.sum() / 1e6),
        "Avg units / store-week": (fa.units.mean(), swc.units.mean()),
        "Avg revenue / store-week ($)": (fa.revenue_usd.mean(), swc.revenue_usd.mean()),
        "Own-brand (Office Depot) share of units": (
            pf.loc[pf.brand_clean == OWN_BRAND, "total_units"].sum() / pf.total_units.sum(),
            pc.loc[pc.brand == OWN_BRAND, "units"].sum() / pc.units.sum()),
    }
    sm = store_month(sw)
    rows["Avg revenue / store-month ($, comp: 20 full months, 4.35-week month)"] = (np.nan, sm.revenue.mean())
    rows["Avg units / store-month (comp)"] = (np.nan, sm.units.mean())
    ov = pd.DataFrame(rows, index=["Full data", "Comp stores"]).T
    ov.to_csv(FIG / "t2_overview_full_vs_comp.csv")
    NUM["overview"] = {k: [None if pd.isna(a) else round(float(a), 4) for a in v] for k, v in rows.items()}

    l1 = pd.concat([pf.groupby("cat_L1").total_units.sum() / pf.total_units.sum(),
                    pc.groupby("cat_L1").units.sum() / pc.units.sum()], axis=1, keys=["Full data", "Comp stores"])
    l1 = l1.fillna(0).sort_values("Full data")
    l1.to_csv(FIG / "t2_L1_mix_full_vs_comp.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(l1))
    ax.barh(y + 0.2, l1["Full data"], height=0.38, color=OTHER, label="Full data")
    ax.barh(y - 0.2, l1["Comp stores"], height=0.38, color=SERIES[0], label="Comp stores")
    ax.set_yticks(y, l1.index)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    for i, (f, c) in enumerate(zip(l1["Full data"], l1["Comp stores"])):
        if c > 0.03:
            ax.text(c + 0.005, i - 0.2, f"{c:.1%}", va="center", fontsize=8, color=INK2)
    ax.legend(loc="lower right")
    title(ax, "Comp stores have the same category mix as the full data",
          "Share of units by category level 1; comp excludes Print & Copy, services and unclassified products")
    source(fig, "Source: full data (290 stores, 105 weeks) vs comp stores (227 stores, 88 weeks)")
    save(fig, "f2_L1_mix_full_vs_comp")

    # timeline: stores in feed per week by state (full data)
    tl = fa.groupby(["week_start", "state"]).store_id.nunique().unstack().fillna(0)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axvspan(pd.Timestamp("2025-02-03"), pd.Timestamp("2026-10-05"), color=GRID, alpha=0.6, lw=0)
    for stt in ["CA", "FL", "TX"]:
        ax.plot(tl.index, tl[stt], color=STATE_COLOR[stt], label=stt)
        ax.text(tl.index[-1] + pd.Timedelta(days=6), tl[stt].iloc[-1], stt, color=INK2, va="center", fontsize=9)
    ax.annotate("2025-01-28: 220 stores join the feed\n(CA, FL, rest of TX)", xy=(pd.Timestamp("2025-01-27"), 70),
                xytext=(pd.Timestamp("2024-10-20"), 105), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("Central CA feed gap\n(7 stores, 19 weeks)", xy=(pd.Timestamp("2026-02-01"), tl.loc["2026-02-02", "CA"]),
                xytext=(pd.Timestamp("2025-10-01"), 30), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.text(pd.Timestamp("2025-02-10"), tl.values.max() * 1.07, "Comp window (88 weeks)", fontsize=8, color=INK2)
    ax.set_ylim(0, tl.values.max() * 1.15)
    ax.set_ylabel("Stores with sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    title(ax, "Store coverage changes over time; comp stores fix the store base",
          "Stores reporting sales each week, by state (full data). Shaded = comp window")
    source(fig, "Source: full data, store x week sales")
    save(fig, "f2_store_timeline_by_state")
    NUM["timeline"] = {"stores_start": int(tl.iloc[0].sum()), "stores_peak": int(tl.sum(axis=1).max()),
                       "stores_end": int(tl.iloc[-1].sum())}


# ---------------------------------------------------------------- 3. states
def states(st, sw, s):
    sm = store_month(sw, ("store_id", "state", "month"))
    per = sm.groupby(["state", "store_id"])[["units", "revenue"]].mean().reset_index()
    t = per.groupby("state").agg(stores=("store_id", "size"), avg_monthly_units=("units", "mean"),
                                 avg_monthly_revenue=("revenue", "mean"), median_monthly_revenue=("revenue", "median"))
    s2 = s.merge(st[["store_id", "state"]], on="store_id")
    own = s2[s2.brand == OWN_BRAND].groupby("state").revenue_usd.sum() / s2.groupby("state").revenue_usd.sum()
    t["own_brand_revenue_share"] = own
    seg = s2.groupby(["state", "segment"]).revenue_usd.sum()
    segshare = (seg / seg.groupby("state").transform("sum")).rename("share").reset_index()
    top = segshare.sort_values(["state", "share"], ascending=[True, False]).groupby("state").head(3)
    t["top_3_segments"] = top.groupby("state").apply(
        lambda d: "; ".join(f"{r.segment} ({r.share:.0%})" for r in d.itertuples()), include_groups=False)
    tb = s2.groupby(["state", "brand"]).revenue_usd.sum()
    tb = (tb / tb.groupby("state").transform("sum")).rename("share").reset_index()
    tb = tb[tb.brand != OWN_BRAND].sort_values(["state", "share"], ascending=[True, False]).groupby("state").head(3)
    t["top_3_national_brands"] = tb.groupby("state").apply(
        lambda d: "; ".join(f"{r.brand} ({r.share:.1%})" for r in d.itertuples()), include_groups=False)
    t.to_csv(FIG / "t3_state_comparison.csv")
    NUM["states"] = json.loads(t.round(4).to_json(orient="index"))

    # top 10 segments + Other by state (revenue share)
    chain = s2.groupby("segment").revenue_usd.sum().sort_values(ascending=False)
    top10 = chain.index[:10]
    mix = segshare.assign(seg=np.where(segshare.segment.isin(top10), segshare.segment, "Other")).groupby(
        ["state", "seg"]).share.sum().unstack()[list(top10) + ["Other"]]
    mix.to_csv(FIG / "t3_state_segment_mix_top10.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.35})
    order = ["CA", "FL", "TX"]
    for ax, col, lab, fmt in [(axes[0], "avg_monthly_revenue", "Avg monthly revenue per store", money),
                              (axes[1], "own_brand_revenue_share", "Own-brand share of revenue", PercentFormatter(1, 0))]:
        v = t.loc[order, col]
        ax.bar(order, v, color=[STATE_COLOR[o] for o in order], width=0.55)
        ax.yaxis.set_major_formatter(fmt)
        ax.grid(axis="x", visible=False)
        for i, x in enumerate(v):
            ax.text(i, x, (f"${x / 1e3:,.0f}k" if col.startswith("avg") else f"{x:.0%}"), ha="center", va="bottom",
                    fontsize=9, color=INK2)
        ax.set_title(lab, fontsize=10)
    axes[1].yaxis.set_major_locator(MultipleLocator(0.05))
    fig_title(fig, "State comparison: CA stores are larger; own-brand share is similar",
              "Comp stores: " + ", ".join(f"{o} {int(t.loc[o, 'stores'])}" for o in order)
              + "; monthly = 4.35-week month, Feb 2025 - Sep 2026")
    source(fig)
    save(fig, "f3_state_comparison")
    return per


# ---------------------------------------------------------------- 4. map
def store_map(st, per, color_col=None, name="f4_store_map", ttl=None, colors=None):
    d = st.merge(per[["store_id", "revenue"]], on="store_id")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.1, 1.3]})
    smax = d.revenue.max()
    for ax, stt in zip(axes, ["CA", "FL", "TX"]):
        x = d[d.state == stt]
        c = STATE_COLOR[stt] if color_col is None else x[color_col].map(colors)
        ax.scatter(x.lng, x.lat, s=320 * x.revenue / smax, c=c, alpha=0.75,
                   edgecolors="#fcfcfb", linewidths=0.8)
        ax.set_title(f"{stt} ({len(x)} stores)", fontsize=10)
        ax.set_aspect(1 / np.cos(np.radians(x.lat.mean())))
        ax.tick_params(labelsize=7)
        for metro, (lo, la) in {"Los Angeles": (-118.24, 34.05), "San Francisco": (-122.42, 37.77),
                                "Miami": (-80.19, 25.76), "Tampa": (-82.46, 27.95), "Orlando": (-81.38, 28.54),
                                "Jacksonville": (-81.66, 30.33), "Houston": (-95.37, 29.76), "Dallas": (-96.80, 32.78),
                                "San Antonio": (-98.49, 29.42), "Austin": (-97.74, 30.27)}.items():
            if x.lng.min() - 0.5 < lo < x.lng.max() + 0.5 and x.lat.min() - 0.5 < la < x.lat.max() + 0.5:
                ax.plot(lo, la, marker="+", color=INK2, ms=7, mew=1.2, zorder=5)
                ax.text(lo + 0.08, la + 0.08, metro, fontsize=7, color=INK2, ha="left", va="bottom", zorder=5)
    handles = [axes[2].scatter([], [], s=320 * v / smax, color=OTHER, label=f"${v / 1e3:,.0f}k / month")
               for v in [100e3, 250e3, 400e3]]
    if colors:
        handles = [axes[0].scatter([], [], s=50, color=c_, label=str(k_)) for k_, c_ in colors.items()] + handles
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.08), fontsize=8,
               labelspacing=1.2, columnspacing=2)
    fig_title(fig, ttl or "Comp stores by average monthly revenue",
              "Bubble area = avg monthly revenue per store (4.35-week month, Feb 2025 - Sep 2026); "
              "axes = longitude / latitude; + = metro centre")
    source(fig)
    save(fig, name)


# ---------------------------------------------------------------- 5. category mix by state
def state_heatmap(st, s):
    s2 = s.merge(st[["store_id", "state"]], on="store_id")
    seg = s2.groupby(["state", "segment"]).revenue_usd.sum().unstack(0)
    share = seg / seg.sum()
    chain = seg.sum(axis=1) / seg.values.sum()
    idx = (share.div(chain, axis=0) * 100)
    top = chain.sort_values(ascending=False).index[:20]
    idx_top = idx.loc[top]
    idx.assign(chain_share=chain).sort_values("chain_share", ascending=False).to_csv(FIG / "t5_state_segment_index.csv")
    cmap = LinearSegmentedColormap.from_list("div", [DIV_LO, DIV_MID, DIV_HI])
    lim = max(abs(idx_top.values - 100).max(), 10)
    fig, ax = plt.subplots(figsize=(7.5, 8))
    im = ax.imshow(idx_top.values, cmap=cmap, norm=TwoSlopeNorm(100, 100 - lim, 100 + lim), aspect="auto")
    ax.set_xticks(range(3), idx_top.columns)
    ax.set_yticks(range(len(top)), [f"{t}  ({chain[t]:.1%})" for t in top], fontsize=8)
    ax.grid(False)
    for i in range(len(top)):
        for j in range(3):
            ax.text(j, i, f"{idx_top.values[i, j]:.0f}", ha="center", va="center", fontsize=8, color=INK)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cb.set_label("Index (100 = chain share)", fontsize=8)
    cb.outline.set_visible(False)
    fig_title(fig, "Category mix by state: share of revenue vs chain (index)",
              "Top 20 segments by chain revenue (chain share in brackets); >100 = state over-indexes vs chain")
    source(fig)
    save(fig, "f5_state_segment_index_heatmap")
    big = idx_top.sub(100).abs().stack().sort_values(ascending=False).head(6)
    NUM["state_index_largest_gaps"] = {f"{a} | {b}": round(float(idx_top.loc[a, b]), 1) for (a, b) in big.index}


# ---------------------------------------------------------------- 6. category trends
def trends(s):
    m = s.groupby(["store_id", "month", "cat_L1"]).revenue_usd.sum()
    sh = (m / m.groupby(["store_id", "month"]).transform("sum")).rename("share").reset_index()
    chain = s.groupby(["month", "cat_L1"]).revenue_usd.sum()
    chain = (chain / chain.groupby("month").transform("sum")).unstack()
    top3 = chain.mean().sort_values(ascending=False).index[:3]
    chain.to_csv(FIG / "t6_chain_monthly_L1_share.csv")
    months = sorted(sh.month.unique())
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, gridspec_kw={"hspace": 0.45})
    for ax, cat, col in zip(axes, top3, SERIES):
        d = [sh[(sh.cat_L1 == cat) & (sh.month == mo)].share.values for mo in months]
        bp = ax.boxplot(d, positions=range(len(months)), widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK2, lw=1), whiskerprops=dict(color=MUTED, lw=0.8),
                        capprops=dict(color=MUTED, lw=0.8), boxprops=dict(lw=0))
        for b in bp["boxes"]:
            b.set_facecolor(col)
            b.set_alpha(0.35)
        ln, = ax.plot(range(len(months)), chain.loc[months, cat].values, color=col, marker="o", ms=4, lw=2)
        ax.legend(handles=[ln], labels=["Chain average"], loc="upper right")
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(f"{cat}: share of store revenue", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(range(len(months)), [mo.strftime("%b\n%y") for mo in months], fontsize=8)
    fig_title(fig, "Category share by month: spread across stores and chain average",
              "Top 3 categories (level 1) by revenue; box = middle 50% of stores")
    source(fig, "Source: comp stores, Feb 2025 - Sep 2026; box = 25th-75th percentile of stores, whiskers 1.5 IQR")
    save(fig, "f6_category_share_trend_top3")
    wk = s.groupby("month").week_start.nunique()
    tot = s.groupby("month").revenue_usd.sum() / wk * WEEKS_PER_MONTH
    NUM["monthly_revenue_M_4.35wk"] = {str(k): round(v / 1e6, 2) for k, v in tot.items()}
    NUM["top3_L1_share_range"] = {c: [round(float(chain[c].min()), 3), round(float(chain[c].max()), 3)] for c in top3}

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot([mo.to_timestamp() for mo in tot.index], tot.values / 227, color=SERIES[0], marker="o", ms=4)
    ax.axvspan(pd.Timestamp("2025-02-15"), pd.Timestamp("2025-04-10"), color=GRID, alpha=0.6, lw=0)
    ax.text(pd.Timestamp("2025-04-15"), tot.max() / 227 * 0.97, "Feb-Apr 2025 one-off surge: revenue +60%, units +35%\n"
            "vs same weeks 2026; led by laptops, desktops, printers, desks", fontsize=8, color=INK2, va="top")
    ax.yaxis.set_major_formatter(money)
    ax.set_ylim(0, tot.max() / 227 * 1.1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    title(ax, "Revenue per store by month", "Avg revenue per comp store, 4.35-week month; one full year only, so seasonality is descriptive")
    source(fig)
    save(fig, "f6_monthly_revenue_per_store")


# ---------------------------------------------------------------- 7a/7b. product lifecycle by type
def lifecycle(pc, pt, s):
    pt = pt.assign(eff_first_week=pd.to_datetime(pt.eff_first_week), eff_last_week=pd.to_datetime(pt.eff_last_week))
    p = pc.merge(pt[["product_id", "in_reach", "intro_type", "exit_type", "failed_intro", "intro_in_reset_week",
                     "rollout_median_lag_wk", "stores_within_4wk_pct", "life_weeks_eff", "lifecycle_eff",
                     "eff_first_week", "eff_last_week"]], on="product_id")
    intro = p[p.intro_type.isin(INTRO_TYPES)]
    exit_ = p[p.exit_type.isin(EXIT_TYPES)]
    ti = intro.intro_type.value_counts().reindex(INTRO_TYPES)
    te = exit_.exit_type.value_counts().reindex(EXIT_TYPES)
    pd.DataFrame({"intros": ti}).to_csv(FIG / "t7_intro_types.csv")
    pd.DataFrame({"exits": te}).to_csv(FIG / "t7_exit_types.csv")
    recent = int((p.intro_type == RECENT).sum())
    NUM["types"] = {"in_reach": int(p.in_reach.sum()), "products": len(p), "intro": ti.to_dict(), "exit": te.to_dict(),
                    "intro_recent_untyped": recent,
                    "lifecycle_eff": p[p.in_reach].lifecycle_eff.value_counts().to_dict(),
                    "failed_intro": int(p.failed_intro.sum()), "intros_in_reset_weeks": int(p.intro_in_reset_week.sum())}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"wspace": 0.6})
    for ax, ser, lab in [(axes[0], ti, f"Introductions ({ti.sum():,} typed + {recent} too recent to judge)"),
                         (axes[1], te, f"Exits ({te.sum():,})")]:
        ax.barh(range(4)[::-1], ser.values, color=[TYPE_COLOR[k] for k in ser.index], height=0.6)
        ax.set_yticks(range(4)[::-1], ser.index)
        ax.grid(axis="y", visible=False)
        for i, v in zip(range(4)[::-1], ser.values):
            ax.text(v, i, f" {v:,} ({v / ser.sum():.0%})", va="center", fontsize=9, color=INK2)
        ax.set_xlim(0, ser.max() * 1.35)
        ax.set_title(lab, fontsize=10)
    fig_title(fig, "What kind of introductions and exits are there?", "Products sold in 20+ comp stores; effective entry / exit = first / last week selling in 25%+ of peak "
             "weekly stores. Rules in priority order (dated > replacement > limited > new; dated > replaced > clearance > "
             "discontinued)")
    source(fig)
    save(fig, "f7a_intro_exit_types")

    # monthly counts by type (stacked; adjacent slots validated)
    intro = intro.assign(month=intro.eff_first_week.dt.to_period("M"))
    exit_ = exit_.assign(month=exit_.eff_last_week.dt.to_period("M"))
    mi = intro.groupby(["month", "intro_type"]).size().unstack().reindex(columns=INTRO_TYPES).fillna(0)
    me = exit_.groupby(["month", "exit_type"]).size().unstack().reindex(columns=EXIT_TYPES).fillna(0)
    mi.to_csv(FIG / "t7_intros_by_month_type.csv")
    me.to_csv(FIG / "t7_exits_by_month_type.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"hspace": 0.35})
    allm = pd.period_range("2025-02", "2026-10", freq="M")
    for ax, mt, types, lab in [(axes[0], mi, INTRO_TYPES, "Introductions by month of effective entry"),
                               (axes[1], me, EXIT_TYPES, "Exits by month of effective exit")]:
        mt = mt.reindex(allm).fillna(0)
        bottom = np.zeros(len(mt))
        for tname in types:
            ax.bar(range(len(mt)), mt[tname], bottom=bottom, color=TYPE_COLOR[tname], width=0.75, label=tname,
                   edgecolor="#fcfcfb", linewidth=1)
            bottom += mt[tname].values
        ax.legend(ncol=4, loc="upper left", fontsize=8)
        ax.set_ylim(0, bottom.max() * 1.25)
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(range(len(allm)), [m.strftime("%b\n%y") for m in allm], fontsize=8)
    fig_title(fig, "Introductions and exits by month and type",
              "Effective entry / exit (25%+ of peak weekly stores); the first and last 8 weeks can't show entries / exits")
    source(fig, "Source: comp stores; first/last 8 weeks of the window cannot show entries/exits (edge buffer)")
    save(fig, "f7b_intro_exit_by_month")

    # new-product share of revenue by month, by intro type
    rv = s.merge(p[["product_id", "intro_type"]], on="product_id")
    rv["grp"] = np.where(rv.intro_type.isin(INTRO_TYPES), rv.intro_type, "existing / below reach")
    sh = rv.groupby(["month", "grp"]).revenue_usd.sum().unstack().fillna(0)
    sh = sh.div(sh.sum(axis=1), axis=0)
    sh.to_csv(FIG / "t7_revenue_share_by_intro_type.csv")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = [m.to_timestamp() for m in sh.index]
    ax.stackplot(x, [sh[t] for t in INTRO_TYPES], colors=[TYPE_COLOR[t] for t in INTRO_TYPES], labels=INTRO_TYPES,
                 edgecolor="#fcfcfb", linewidth=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    ax.set_ylim(0, sh[INTRO_TYPES].sum(axis=1).max() * 1.3)
    title(ax, "Revenue share of products introduced in the window",
          "Share of comp-store revenue by intro type; remainder = products on shelf at start or below reach")
    source(fig)
    save(fig, "f7b_new_product_revenue_share")
    NUM["intro_revenue_share_last_month"] = {t: round(float(sh[t].iloc[-1]), 4) for t in INTRO_TYPES}

    # rollout speed and final coverage by intro type
    intro = intro.assign(coverage=intro.n_stores / 227)
    r = intro.groupby("intro_type").agg(n=("product_id", "size"), median_lag_wk=("rollout_median_lag_wk", "median"),
                                        within4_median=("stores_within_4wk_pct", "median"),
                                        coverage_median=("coverage", "median"),
                                        failed_share=("failed_intro", "mean"),
                                        in_reset_week_share=("intro_in_reset_week", "mean")).reindex(INTRO_TYPES)
    r.to_csv(FIG / "t7_rollout_by_intro_type.csv")
    NUM["rollout_by_type"] = json.loads(r.round(3).to_json(orient="index"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.45})
    for ax, col, lab, fmt in [(axes[0], "rollout_median_lag_wk", "Weeks from first store to typical store", None),
                              (axes[1], "coverage", "Final store coverage (share of 227)", PercentFormatter(1, 0))]:
        d = [intro.loc[intro.intro_type == t, col].dropna().values for t in INTRO_TYPES]
        bp = ax.boxplot(d, orientation="horizontal", positions=range(4)[::-1], widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=MUTED, lw=0.8),
                        capprops=dict(color=MUTED, lw=0.8), boxprops=dict(lw=0))
        for b, t in zip(bp["boxes"], INTRO_TYPES):
            b.set_facecolor(TYPE_COLOR[t])
            b.set_alpha(0.6)
        ax.set_yticks(range(4)[::-1], INTRO_TYPES)
        if fmt:
            ax.xaxis.set_major_formatter(fmt)
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y", visible=False)
    fig_title(fig, "Rollout speed and reach by intro type", "Intros typed by rule; 'recent' intros excluded")
    source(fig, "Source: comp stores; lag = weeks between first sale in any store and first sale in each store (median per product)")
    save(fig, "f7b_rollout_by_type")

    # survival (Kaplan-Meier) by intro type: weeks from intro to exit, censored at window end
    fig, ax = plt.subplots(figsize=(8, 4))
    km_out = {}
    for t in INTRO_TYPES:
        d = intro[intro.intro_type == t]
        dur = d.life_weeks_eff.values
        ev = d.lifecycle_eff.str.endswith("exited").values
        times = np.sort(np.unique(dur[ev]))
        surv, sv = [], 1.0
        for tt in times:
            at_risk = (dur >= tt).sum()
            sv *= 1 - ((dur == tt) & ev).sum() / at_risk
            surv.append(sv)
        ax.step(np.r_[0, times], np.r_[1, surv], where="post", color=TYPE_COLOR[t], label=t)
        km_out[t] = round(float(np.r_[1, surv][np.searchsorted(np.r_[0, times], 52, side="right") - 1]), 3)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Weeks since effective entry")
    ax.legend(loc="lower left")
    title(ax, "How long do introductions last?", "Share still selling (Kaplan-Meier, censored at window end), by intro type")
    source(fig)
    save(fig, "f7b_intro_survival")
    NUM["survival_52wk"] = km_out

    # intro / exit intensity by segment
    seg = p[p.in_reach].groupby("segment").agg(products=("product_id", "size"),
                                               intros=("intro_type", lambda x: x.isin(INTRO_TYPES).sum()),
                                               new=("intro_type", lambda x: (x == "new").sum()),
                                               exits=("exit_type", lambda x: x.isin(EXIT_TYPES).sum()),
                                               discontinued=("exit_type", lambda x: (x == "discontinued").sum()))
    seg["intro_rate"] = seg.intros / seg.products
    seg["exit_rate"] = seg.exits / seg.products
    seg = seg[seg.products >= 50].sort_values("intro_rate", ascending=False)
    seg.to_csv(FIG / "t7_segment_intro_exit_rates.csv")
    NUM["segments_highest_intro_rate"] = seg.intro_rate.head(5).round(3).to_dict()
    NUM["segments_highest_exit_rate"] = seg.sort_values("exit_rate", ascending=False).exit_rate.head(5).round(3).to_dict()

    top = seg.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(top))
    ax.barh(y + 0.2, top.intro_rate, height=0.38, color=SERIES[0], label="Intro rate")
    ax.barh(y - 0.2, top.exit_rate, height=0.38, color=SERIES[1], label="Exit rate")
    ax.set_yticks(y, [f"{i} ({n})" for i, n in zip(top.index, top.products)], fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    title(ax, "Segments with the most churn", "Intros and exits as a share of products sold in 20+ stores (segments with 50+ such products)")
    source(fig)
    save(fig, "f7b_segment_churn")


def main():
    pc, pt, st, sw, s = load()
    overview(pc, st, sw)
    per = states(st, sw, s)
    per.to_csv(FIG / "t4_store_avg_monthly.csv", index=False)
    store_map(st, per)
    state_heatmap(st, s)
    trends(s)
    lifecycle(pc, pt, s)
    (FIG / "eda_numbers.json").write_text(json.dumps(NUM, indent=2, default=str))
    print(json.dumps(NUM, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
