"""Steps 8-9 of EDA plan v2: store clustering on category mix, evaluation, and intro/exit by type x cluster.
Needs: *_comp tables (05), product_types_comp.csv + intro_store_first_week.csv (07)
Output:
  analysis/data/eda/store_clusters.csv           store_id, cluster, cluster_name, features and outcomes
  analysis/output/clusters/                  figures (png), tables (csv), cluster_numbers.json
Features (inputs): segment revenue shares per store on products ON SHELF AT START (avoids leaking intros into the mix),
  small segments folded into 'Other', centred log-ratio, z-scored across stores (= indexed to the chain), plus own-brand
  share, price-tier skew and dated-item share. Size, location and intro/exit outcomes are NOT inputs (used to profile).
Method: PCA (80% variance) -> k-means; k chosen by silhouette among 3-7 with 20+ stores per cluster.
  Stores that k-means isolates in a group of < 20 at k = 3 (small-format stores) are set aside as their own group.
Relevance is also tested after removing store size (outcomes residualised on log products sold per week),
  because adoption rates rise with range breadth.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from viz_style import plt, SERIES, STATE_COLOR, INK, INK2, MUTED, GRID, OTHER, fig_title, source
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis" / "data"
OUTD = ROOT / "analysis" / "output" / "clusters"
OUTD.mkdir(parents=True, exist_ok=True)
SEED = 440
OWN_BRAND = "Office Depot"
MIN_SEG_SHARE = 0.0025          # segments below 0.25% of chain revenue folded into 'Other'
HALF = pd.Timestamp("2025-12-29")  # split for stability test (44 + 44 weeks)
RECENT_FROM = pd.Timestamp("2026-04-06")  # last 6 months for new-product revenue share
ADOPT_CUTOFF = pd.Timestamp("2026-06-15")  # intros up to here have >= 16 weeks to reach stores
INTRO_TYPES = ["new", "replacement", "limited rollout", "dated / seasonal"]
NUM = {}


def load():
    pc = pd.read_csv(DATA / "products_comp.csv", encoding="utf-8-sig")
    pt = pd.read_csv(DATA / "eda" / "product_types_comp.csv", encoding="utf-8-sig",
                     parse_dates=["eff_first_week", "eff_last_week"])
    st = pd.read_csv(DATA / "stores_comp.csv", dtype={"zip": str})
    s = pd.read_parquet(DATA / "sales_weekly_comp.parquet", columns=["week_start", "store_id", "product_id", "revenue_usd"])
    s["week_start"] = pd.to_datetime(s.week_start)
    return pc, pt, st, s


def price_tier(pc):
    """Tercile of each product's median price within its subsegment (subsegments with 6+ priced products)."""
    d = pc.dropna(subset=["median_price_usd"]).copy()
    n = d.groupby("subsegment").product_id.transform("size")
    d = d[n >= 6]
    d["tier"] = d.groupby("subsegment").median_price_usd.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
    return d.set_index("product_id").tier


def features(s, pc, pt, weeks=None):
    on_shelf = set(pt.loc[pt.lifecycle_eff.str.startswith("on shelf"), "product_id"])
    d = s[s.product_id.isin(on_shelf)]
    if weeks is not None:
        d = d[d.week_start.between(*weeks)]
    d = d.merge(pc[["product_id", "segment", "brand", "title_year"]], on="product_id")
    chain = d.groupby("segment").revenue_usd.sum() / d.revenue_usd.sum()
    keep = chain[chain >= MIN_SEG_SHARE].index
    d["seg"] = np.where(d.segment.isin(keep), d.segment, "Other (small segments)")
    m = d.groupby(["store_id", "seg"]).revenue_usd.sum().unstack(fill_value=0)
    share = m.div(m.sum(axis=1), axis=0)
    tier = price_tier(pc)
    d["tier"] = d.product_id.map(tier)
    tot = d.groupby("store_id").revenue_usd.sum()
    extra = pd.DataFrame({
        "own_brand_share": d[d.brand == OWN_BRAND].groupby("store_id").revenue_usd.sum() / tot,
        "price_skew": (d[d.tier == "high"].groupby("store_id").revenue_usd.sum()
                       - d[d.tier == "low"].groupby("store_id").revenue_usd.sum()) / d[d.tier.notna()].groupby("store_id").revenue_usd.sum(),
        "dated_share": d[d.title_year.notna()].groupby("store_id").revenue_usd.sum() / tot,
    }).fillna(0)
    return share, extra


def design(share, extra):
    logs = np.log(share.clip(lower=1e-5))
    clr = logs.sub(logs.mean(axis=1), axis=0)
    z = (clr - clr.mean()) / clr.std()
    ez = (extra - extra.mean()) / extra.std()
    w = np.sqrt(z.shape[1]) / 3          # the 3 extras together carry ~1/3 of the segment block's variance
    return pd.concat([z, ez * w], axis=1)


def fit(X, k):
    pca = PCA(n_components=0.8, random_state=SEED).fit(X)
    Z = pca.transform(X)
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
    return Z, km.labels_, pca


def eta2(y, g):
    y = pd.Series(y).astype(float)
    g = pd.Series(g, index=y.index)
    ok = y.notna()
    y, g = y[ok], g[ok]
    grand = y.mean()
    between = sum(len(v) * (v.mean() - grand) ** 2 for _, v in y.groupby(g))
    return between / ((y - grand) ** 2).sum()


def outcomes(s, pt, st):
    """Per-store intro / exit outcomes (used to evaluate and profile clusters, never as inputs)."""
    tot_recent = s[s.week_start >= RECENT_FROM].groupby("store_id").revenue_usd.sum()
    r = s[s.week_start >= RECENT_FROM].merge(pt[["product_id", "intro_type"]], on="product_id")
    o = pd.DataFrame(index=st.store_id)
    for t in INTRO_TYPES:
        o[f"rev_share_{t}"] = r[r.intro_type == t].groupby("store_id").revenue_usd.sum() / tot_recent
    fs = pd.read_csv(DATA / "eda" / "intro_store_first_week.csv", parse_dates=["store_first_week"])
    elig = pt[pt.intro_type.isin(INTRO_TYPES) & (pt.eff_first_week <= ADOPT_CUTOFF)]
    fs = fs.merge(elig[["product_id", "intro_type"]], on="product_id")
    first = fs.groupby("product_id").store_first_week.transform("min")
    fs["lag"] = (fs.store_first_week - first).dt.days // 7
    for t in INTRO_TYPES:
        n_t = (elig.intro_type == t).sum()
        x = fs[fs.intro_type == t]
        o[f"adopt_rate_{t}"] = x.groupby("store_id").product_id.nunique() / n_t
        o[f"adopt_lag_{t}"] = x.groupby("store_id").lag.median()
    # exposure to later-discontinued products: share of first-half revenue from products that exit as 'discontinued'
    first_half = s[s.week_start < HALF]
    disc = set(pt.loc[pt.exit_type == "discontinued", "product_id"])
    o["rev_share_later_discontinued"] = (first_half[first_half.product_id.isin(disc)].groupby("store_id").revenue_usd.sum()
                                         / first_half.groupby("store_id").revenue_usd.sum())
    return o.fillna(0)


def main():
    pc, pt, st, s = load()
    share_all, extra_all = features(s, pc, pt)
    X_all = design(share_all, extra_all)
    Z0 = PCA(n_components=0.8, random_state=SEED).fit_transform(X_all)
    l0 = KMeans(n_clusters=3, n_init=50, random_state=SEED).fit(Z0).labels_
    small = [g for g, n in zip(*np.unique(l0, return_counts=True)) if n < 20]
    small_format = X_all.index[np.isin(l0, small)]
    share, extra = share_all.drop(small_format), extra_all.drop(small_format)
    X = design(share, extra)
    NUM["inputs"] = {"stores_all": len(X_all), "small_format_set_aside": [int(i) for i in small_format],
                     "stores_clustered": len(X), "segment_features": int(share.shape[1]),
                     "extra_features": list(extra.columns)}

    # ---- choose k ----
    pca = PCA(n_components=0.8, random_state=SEED).fit(X)
    Z = pca.transform(X)
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_),
                     "min_size": int(np.bincount(km.labels_).min())})
    ks = pd.DataFrame(rows)
    ks.to_csv(OUTD / "t8_k_selection.csv", index=False)
    cand = ks[(ks.k.between(3, 7)) & (ks.min_size >= 20)]
    k = int(cand.sort_values("silhouette", ascending=False).k.iloc[0]) if len(cand) else 4
    NUM["pca_components"] = int(pca.n_components_)
    NUM["k_selection"] = ks.round(4).to_dict(orient="records")
    NUM["k"] = k

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"wspace": 0.35})
    axes[0].plot(ks.k, ks.inertia, color=SERIES[0], marker="o")
    axes[0].set_title("Within-cluster spread (elbow)", fontsize=10)
    axes[1].plot(ks.k, ks.silhouette, color=SERIES[0], marker="o")
    axes[1].set_title("Silhouette (higher = better separated)", fontsize=10)
    for ax in axes:
        ax.axvline(k, color=MUTED, lw=1, ls="--")
        ax.set_xlabel("k (number of clusters)")
    fig_title(fig, f"Choosing the number of clusters: k = {k}",
              f"k-means on {pca.n_components_} principal components (80% of variance); k limited to 3-7 with 20+ stores per cluster")
    source(fig)
    fig.savefig(OUTD / "f8_k_selection.png")
    plt.close(fig)

    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
    # order clusters by size (largest = 1) for stable naming
    order = pd.Series(km.labels_).value_counts().index
    remap = {old: new for new, old in enumerate(order, 1)}
    lab = pd.Series([remap[l] for l in km.labels_], index=X.index, name="cluster")
    sil = silhouette_score(Z, lab)

    # ---- stability: features from each half of the period, same k ----
    labs = []
    for w in [(pd.Timestamp("2025-02-03"), HALF - pd.Timedelta(days=1)), (HALF, pd.Timestamp("2026-10-05"))]:
        sh_, ex_ = features(s, pc, pt, w)
        sh_, ex_ = sh_.drop(small_format, errors="ignore"), ex_.drop(small_format, errors="ignore")
        sh_ = sh_.reindex(columns=share.columns, fill_value=0)
        Xh = design(sh_, ex_).reindex(X.index)
        Zh = PCA(n_components=pca.n_components_, random_state=SEED).fit_transform(Xh.fillna(0))
        labs.append(KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Zh).labels_)
    ari_halves = adjusted_rand_score(labs[0], labs[1])
    ari_full_h1 = adjusted_rand_score(lab, labs[0])
    ari_full_h2 = adjusted_rand_score(lab, labs[1])

    # ---- relevance: do intro / exit outcomes differ more between clusters than within? ----
    o_all = outcomes(s, pt, st)
    o = o_all.reindex(X.index)
    sw = pd.read_csv(DATA / "store_week_comp.csv")
    size = sw.groupby("store_id").agg(avg_weekly_revenue=("revenue_usd", "mean"), avg_weekly_products=("n_products", "mean"))
    logsize = np.log(size.avg_weekly_products.reindex(X.index))
    rng = np.random.default_rng(SEED)
    rel = []
    state = st.set_index("store_id").state.reindex(X.index)
    for col in o.columns:
        y = o[col]
        b = np.polyfit(logsize, y, 1)
        resid = y - np.polyval(b, logsize)
        e, e_adj = eta2(y, lab.values), eta2(resid, lab.values)
        perm = np.array([eta2(resid, rng.permutation(lab.values)) for _ in range(500)])
        rel.append({"outcome": col, "eta2_clusters": e, "eta2_size_adjusted": e_adj,
                    "eta2_random_median": np.median(perm), "p_value_size_adjusted": (np.sum(perm >= e_adj) + 1) / (len(perm) + 1),
                    "eta2_state": eta2(y, state.values), "corr_with_log_size": float(np.corrcoef(logsize, y)[0, 1])})
    rel = pd.DataFrame(rel)
    rel.to_csv(OUTD / "t8_relevance_eta2.csv", index=False)

    # ---- comparability: weekly revenue (relative to chain) correlates more within clusters? ----
    wk = s.groupby(["store_id", "week_start"]).revenue_usd.sum().unstack()
    rel_wk = np.log(wk.div(wk.sum(axis=0), axis=1))
    rel_wk = rel_wk.sub(rel_wk.mean(axis=1), axis=0).reindex(X.index)
    C = np.corrcoef(rel_wk.values)
    same = lab.values[:, None] == lab.values[None, :]
    off = ~np.eye(len(lab), dtype=bool)
    comp = {"within": float(C[same & off].mean()), "between": float(C[~same].mean())}

    NUM["evaluation"] = {"silhouette": round(float(sil), 3), "ari_half1_vs_half2": round(float(ari_halves), 3),
                         "ari_full_vs_half1": round(float(ari_full_h1), 3), "ari_full_vs_half2": round(float(ari_full_h2), 3),
                         "sizes": lab.value_counts().sort_index().to_dict(),
                         "weekly_corr_within_vs_between": {a: round(b, 3) for a, b in comp.items()},
                         "relevance": rel.round(4).to_dict(orient="records")}

    # ---- stability of the continuous mix axes (PC scores, same PCA) between halves ----
    Xh_list = []
    for w in [(pd.Timestamp("2025-02-03"), HALF - pd.Timedelta(days=1)), (HALF, pd.Timestamp("2026-10-05"))]:
        sh_, ex_ = features(s, pc, pt, w)
        sh_, ex_ = sh_.drop(small_format, errors="ignore"), ex_.drop(small_format, errors="ignore")
        Xh_list.append(design(sh_.reindex(columns=share.columns, fill_value=0), ex_).reindex(X.index).fillna(0))
    P1, P2 = pca.transform(Xh_list[0]), pca.transform(Xh_list[1])
    NUM["evaluation"]["mix_axis_corr_half1_vs_half2"] = {f"PC{i + 1}": round(float(np.corrcoef(P1[:, i], P2[:, i])[0, 1]), 3)
                                                         for i in range(2)}
    NUM["evaluation"]["pca_variance_PC1_PC2"] = [round(float(v), 3) for v in pca.explained_variance_ratio_[:2]]
    loadings = pd.Series(pca.components_[0], index=X.columns).sort_values()
    NUM["PC1_loadings"] = {"negative": loadings.head(6).round(2).to_dict(), "positive": loadings.tail(6).round(2).to_dict()}

    # ---- names (rule-based on the profile, so they survive re-runs) ----
    idx = (share.groupby(lab).mean() / share.mean()) * 100
    tech = [c for c in idx.columns if any(t in c for t in ["Desktop Computers", "Laptop Computers", "Furniture > Desks",
                                                           "File Cabinets"])]
    basic = [c for c in idx.columns if any(t in c for t in ["Office Supplies > Storage", "Tape & Adhesives",
                                                            "Presentation Boards", "Sticky Notes"])]
    tech_c = idx[tech].mean(axis=1).idxmax()
    basic_c = idx[basic].mean(axis=1).drop(tech_c).idxmax()
    names = {c: "Balanced core" for c in idx.index}
    names[tech_c] = "Tech & furniture"
    names[basic_c] = "Basic supplies & own brand"
    names[0] = "Small format"
    NUM["cluster_names"] = {int(k_): v for k_, v in names.items()}

    # ---- store table incl. small-format group ----
    Zall = pca.transform(design(share_all.reindex(columns=share.columns, fill_value=0), extra_all).reindex(columns=X.columns))
    stx = st.set_index("store_id")
    out = pd.DataFrame(index=X_all.index)
    out["cluster"] = lab.reindex(out.index).fillna(0).astype(int)
    out["cluster_name"] = out.cluster.map(names)
    out["mix_pc1"], out["mix_pc2"] = Zall[:, 0].round(3), Zall[:, 1].round(3)
    out = out.join(stx[["state", "cohort", "city_state", "lat", "lng"]]).join(size).join(extra_all).join(o_all)
    out["avg_monthly_revenue"] = out.avg_weekly_revenue * 52 / 12
    out.index.name = "store_id"
    out[["cluster", "cluster_name", "mix_pc1", "mix_pc2", "own_brand_share", "price_skew", "dated_share"]].round(4).to_csv(
        DATA / "eda" / "store_clusters.csv")
    out.to_csv(OUTD / "store_cluster_profile_full.csv")

    order_c = [1, 2, 3, 0]
    lbl = {c: f"{c if c else 'SF'}. {names[c]}" for c in order_c}
    CCOL = {1: SERIES[0], 2: SERIES[1], 3: SERIES[2], 0: OTHER}

    summ = out.groupby("cluster").agg(stores=("state", "size"), avg_monthly_revenue=("avg_monthly_revenue", "mean"),
                                      avg_weekly_products=("avg_weekly_products", "mean"),
                                      own_brand_share=("own_brand_share", "mean"), price_skew=("price_skew", "mean"),
                                      dated_share=("dated_share", "mean"),
                                      pct_CA=("state", lambda x: (x == "CA").mean()),
                                      pct_FL=("state", lambda x: (x == "FL").mean()),
                                      pct_TX=("state", lambda x: (x == "TX").mean())).reindex(order_c)
    summ.insert(0, "name", [names[c] for c in summ.index])
    summ.to_csv(OUTD / "t8_cluster_profile.csv")
    idx_all = (share_all.groupby(out.cluster).mean() / share_all.mean()) * 100
    idx_all.T.to_csv(OUTD / "t8_cluster_segment_index.csv")
    NUM["profile"] = json.loads(summ.round(4).to_json(orient="index"))
    NUM["segments_over"] = {int(c): idx_all.loc[c].sort_values(ascending=False).head(4).round(0).to_dict() for c in order_c}
    NUM["segments_under"] = {int(c): idx_all.loc[c].sort_values().head(4).round(0).to_dict() for c in order_c}

    # figure: segment index heatmap for the most differentiating segments
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from viz_style import DIV_LO, DIV_MID, DIV_HI
    spread = idx_all.loc[[1, 2, 3]].std().sort_values(ascending=False)
    segs = spread.index[:16]
    H = idx_all.loc[order_c, segs].T
    fig, ax = plt.subplots(figsize=(8.5, 7))
    lim = min(max(abs(H.values - 100).max(), 10), 60)
    im = ax.imshow(H.values, cmap=LinearSegmentedColormap.from_list("d", [DIV_LO, DIV_MID, DIV_HI]),
                   norm=TwoSlopeNorm(100, 100 - lim, 100 + lim), aspect="auto")
    ax.set_xticks(range(len(order_c)), [lbl[c].replace(". ", ".\n", 1) for c in order_c], fontsize=8)
    ax.set_yticks(range(len(segs)), segs, fontsize=8)
    ax.xaxis.tick_top()
    ax.grid(False)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H.values[i, j]:.0f}", ha="center", va="center", fontsize=8, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cb.set_label("Index (100 = chain)", fontsize=8)
    cb.outline.set_visible(False)
    fig_title(fig, "What sets the clusters apart: segment share vs chain",
              "16 segments that differ most between clusters 1-3; products on shelf at start; SF = small format (8 stores, set aside)")
    source(fig)
    fig.savefig(OUTD / "f8_cluster_segment_index.png")
    plt.close(fig)

    # figure: stores on the two main mix axes
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for c in order_c:
        d = out[out.cluster == c]
        ax.scatter(d.mix_pc1, d.mix_pc2, s=30 if c else 40, color=CCOL[c], edgecolors="#fcfcfb", linewidths=0.8,
                   label=f"{lbl[c]} ({len(d)})", marker="o" if c else "D", zorder=3)
    ax.set_xlabel(f"Mix axis 1 ({pca.explained_variance_ratio_[0]:.0%} of variance): tech, dated & premium  <->  "
                  "core supplies & own brand", fontsize=9)
    ax.set_ylabel(f"Mix axis 2 ({pca.explained_variance_ratio_[1]:.0%})", fontsize=9)
    ax.legend(loc="best", fontsize=8)
    fig_title(fig, "Stores sit on a continuum: clusters are bands, not islands",
              f"Silhouette {sil:.2f}; mix axes are stable between halves of the period (r = "
              f"{NUM['evaluation']['mix_axis_corr_half1_vs_half2']['PC1']:.2f} / "
              f"{NUM['evaluation']['mix_axis_corr_half1_vs_half2']['PC2']:.2f}), cluster borders less so")
    source(fig)
    fig.savefig(OUTD / "f8_mix_axes_scatter.png")
    plt.close(fig)

    # figure: map small multiples, one row per cluster
    fig, axes = plt.subplots(len(order_c), 3, figsize=(11, 8), gridspec_kw={"width_ratios": [1, 1.1, 1.3], "hspace": 0.15})
    for i, c in enumerate(order_c):
        for j, stt in enumerate(["CA", "FL", "TX"]):
            ax = axes[i, j]
            bg = out[out.state == stt]
            ax.scatter(bg.lng, bg.lat, s=8, color="#e1e0d9", zorder=1)
            d = bg[bg.cluster == c]
            ax.scatter(d.lng, d.lat, s=22, color=CCOL[c] if c else INK2, edgecolors="#fcfcfb", linewidths=0.6, zorder=2)
            ax.set_aspect(1 / np.cos(np.radians(bg.lat.mean())))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(stt, fontsize=10)
            if j == 0:
                ax.set_ylabel(lbl[c].replace(". ", ".\n", 1), fontsize=8, rotation=0, ha="right", va="center")
            ax.text(0.02, 0.04, f"{len(d)}", transform=ax.transAxes, fontsize=8, color=INK2)
    fig_title(fig, "Where the clusters are", "Each row = one cluster (coloured) against all comp stores (grey); number = stores")
    source(fig)
    fig.savefig(OUTD / "f8_cluster_map.png")
    plt.close(fig)

    # figure: relevance, raw vs size-adjusted
    show = rel.copy()
    show["label"] = (show.outcome.str.replace("rev_share_later_discontinued", "revenue share: products later discontinued")
                     .str.replace("rev_share_", "revenue share: ").str.replace("adopt_rate_", "adoption rate: ")
                     .str.replace("adopt_lag_", "adoption lag: "))
    show = show.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(show))
    ax.barh(y + 0.2, show.eta2_clusters, height=0.38, color=OTHER, label="Raw")
    ax.barh(y - 0.2, show.eta2_size_adjusted, height=0.38, color=SERIES[0], label="After removing store size")
    ax.scatter(show.eta2_random_median, y - 0.2, marker="|", color=INK, s=60, label="Random grouping (median)", zorder=3)
    ax.set_yticks(y, show.label, fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig_title(fig, "Do intro / exit outcomes differ between clusters?",
              "Share of store-to-store variation explained by cluster (eta squared); clusters 1-3, 219 stores")
    source(fig)
    fig.savefig(OUTD / "f8_relevance.png")
    plt.close(fig)

    # ---- step 9: intro / exit by type x cluster (raw means and size-adjusted means) ----
    t9 = out.groupby("cluster")[list(o.columns)].mean().reindex(order_c)
    ls_all = np.log(out.avg_weekly_products)
    adj = pd.DataFrame(index=out.index)
    for col in o.columns:
        b = np.polyfit(ls_all.loc[X.index], out.loc[X.index, col], 1)
        adj[col] = out[col] - np.polyval(b, ls_all) + out.loc[X.index, col].mean()
    t9_adj = adj.groupby(out.cluster).mean().reindex(order_c)
    t9.insert(0, "name", [names[c] for c in order_c])
    t9_adj.insert(0, "name", [names[c] for c in order_c])
    t9.to_csv(OUTD / "t9_type_x_cluster_raw.csv")
    t9_adj.to_csv(OUTD / "t9_type_x_cluster_size_adjusted.csv")
    NUM["type_x_cluster_raw"] = json.loads(t9.round(4).to_json(orient="index"))
    NUM["type_x_cluster_size_adjusted"] = json.loads(t9_adj.round(4).to_json(orient="index"))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"wspace": 0.45})
    panels = [("adopt_rate_", "Adoption rate: share of intros carried"), ("rev_share_", "Revenue share of intros (Apr-Sep 2026)")]
    xs = np.arange(len(order_c))
    for ax, (pre, ttl) in zip(axes[:2], panels):
        wdt = 0.2
        for i, t in enumerate(INTRO_TYPES):
            ax.bar(xs + (i - 1.5) * wdt, t9[f"{pre}{t}"], width=wdt, color=SERIES[i], label=t, edgecolor="#fcfcfb", linewidth=1)
        ax.set_xticks(xs, [lbl[c].split(". ")[0] for c in order_c])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="x", visible=False)
    for ax in axes[:2]:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    axes[0].legend(fontsize=7, loc="upper left", ncol=2)
    axes[0].set_ylim(0, 1.2)
    axes[0].set_yticks(np.arange(0, 1.01, 0.2))
    ax = axes[2]
    ax.bar(xs - 0.18, t9.rev_share_later_discontinued, width=0.36, color=OTHER, label="Raw")
    ax.bar(xs + 0.18, t9_adj.rev_share_later_discontinued, width=0.36, color=SERIES[0], label="Size-adjusted (SF extrapolated)")
    ax.set_xticks(xs, [lbl[c].split(". ")[0] for c in order_c])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_title("Revenue share from products later discontinued", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(fontsize=7, loc="upper left")
    fig_title(fig, "Introductions and exits by type and cluster",
              "  |  ".join(lbl[c] for c in order_c) + "   (adoption: intros by 2026-06-15; exposure: Feb-Dec 2025 revenue)")
    source(fig)
    fig.savefig(OUTD / "f9_type_x_cluster.png")
    plt.close(fig)

    (OUTD / "cluster_numbers.json").write_text(json.dumps(NUM, indent=2, default=str))
    print(json.dumps({k_: NUM[k_] for k_ in ["cluster_names", "profile", "segments_over", "segments_under", "PC1_loadings",
                                             "type_x_cluster_raw", "type_x_cluster_size_adjusted"]}, indent=1, default=str))
    print(NUM["evaluation"]["mix_axis_corr_half1_vs_half2"], NUM["evaluation"]["pca_variance_PC1_PC2"])


if __name__ == "__main__":
    main()
