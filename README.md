# Office Depot: what is each store worth to the network?

Retail Analytics (UCLA Anderson, Fall 2026) group project. We're data scientists at Office Depot (ODP) asking: **when Office Depot closes a store, how much of its sales does the company keep in its other stores nearby, and so what is a store actually worth to the network?**

**Why now:** ODP's *Optimize for Growth* plan (Feb 2025) is shrinking the retail footprint through 2028: 869 → 822 stores in 2025, and the company was taken private by Atlas Holdings in Dec 2025. Every closure trades rent and labor savings against lost sales. We measure the lost-sales side.

## Headline result

- **About 25–35% of a closed store's sales is recaptured by its nearest Office Depot stores** once things settle, 3–6 months after closing. Measured across 30 verified closures, with a 95% range of roughly 11–52%.
- **About 65–75% leaves the store network:** to officedepot.com, B2B delivery, competitors, or no purchase. We can't see which.
- **Recapture spreads across the nearest 4–6 stores.** The single nearest store picks up only about 16%.
- **Isolated closures** (the only store left is 20+ miles away) **keep about 0%**.
- **Before closing, a store runs a liquidation sale:** it starts about 9 weeks out, peaks at about 2.9× normal units, and sells about 9 extra weeks of normal volume. Neighbors don't lose sales during it.
- **So a store's value to the network ≈ its sales × (1 − recapture):** about 65–75% of its sales if it has other stores within 20 miles, about 100% if it's isolated.

Full method, checks and limitations: [`closures/README.md`](closures/README.md).

## Storyline: rough flow for the 20-minute presentation

Four speakers (A–D), each about 5 minutes. The order and split are a starting point; the deck builder can adjust them. Every section should say **who should care and why** (the professor's main grading lens). Aim for about 10–13 content slides in total.

| Order | Section | Speaker | Content | Sources in the repo |
|---|---|---|---|---|
| 1 | **The company and the question** | A | Office Depot / ODP, the retail decline, *Optimize for Growth* store closures, Atlas take-private. The question: what is a store worth to the network? | Sources below |
| 2 | **Data and data quality** | A | Weekly store × product sales, 290 stores in CA/FL/TX, Oct 2024 – Oct 2026; comp set of 227 stores. Issues: duplicated Aug-2026 weeks, revenue = units × national price, tracking gaps, store-level product "stops" unreliable. One line on the pivot: we started with product introductions and exits, but those are chain-wide decisions, so we moved to store closures. | `EDA_README.md`, `deliverables/` (Yang's EDA deck), data-issue list below |
| 3 | **Types of stores** | B | Store clusters, how they differ in revenue and mix, map | `scripts/09_store_clusters.py`, `scripts/10_cluster_stress_test.py`, Yang's EDA deck |
| 4 | **Bridge: which stores closed** | B | 35 stores stop reporting; 33 are real closures (2 are feed drops). How we told closures from tracking gaps: liquidation spike, store locator, archived pages. Closed stores were weaker (about 0.74× their state's average) and closed mostly as leases ended. *Nice to have: which store types the closures came from.* | `closures/04_closure_vs_tracking_gap.py`, `closures/output/04_closure_vs_gap_paths.png`, `04_summary.txt` |
| 5 | **Method** | C (method owner) | Catchment = 5 nearest stores within 20 mi; dose = closed store's sales ÷ catchment's sales; compare against stores in the same metro each week; one pooled regression over all closures; recapture share = R. The equation in plain words. | `closures/README.md` (Method section) |
| 6 | **Why we trust it (model performance)** | C | No effect before closure (+1%); fake closures ≈ 0; result stable leaving out any closure, without Houston, with 3 stores, in units, metro vs state comparison; why the placebo gives the uncertainty; what we fixed along the way (chained closures, metro drift, baseline scaling) | `closures/output/06_headline.txt`, `06_sensitivity.csv`, `06_loo.csv` |
| 7 | **What happens when a store closes** | D | Walk through one closure: the liquidation sale, then its neighbors picking up sales | `closures/output/07_liquidation.txt`, `04_closure_vs_gap_paths.png`; *an example-closure chart still needs making* |
| 8 | **Results** | D | Recapture over time (liquidation 15–18%, hangover 23–25%, steady state 26–35%); spread across 4–6 stores; isolated ≈ 0 | `closures/output/06_curve.png`, `06_rank.png`, `06_main.csv` |
| 9 | **What a store is worth, and what we can't see** | D | Value ≈ sales × (1 − recapture). Optional break-even: at about 22% gross margin (check ODP's 10-K), closing a store with neighbors loses about 15% of its sales in gross profit, so a closure pays off if its rent, labor and other fixed costs exceed about 15% of its sales. Limitations: online, B2B and competitor shifts are invisible; one average rate. | `closures/README.md` (Limitations) |
| 10 | **External data to acquire, and stakeholders** | A | Data: online orders by ZIP code, loyalty IDs, B2B sign-ups, foot traffic or card spending, competitor locations, lease and rent data. Stakeholders: real estate and finance, store operations, supply chain, marketing (win-back offers), landlords, suppliers (e.g. HP), Atlas. | Brief items 7 and 8 |

Rough timing: A about 5.5 min (sections 1, 2, 10), B about 4.5 min (3, 4), C about 5 min (5, 6), D about 5 min (7–9).

## What's next

1. **Build the first deck** following the flow above, using the charts and numbers listed. The method owner (C) will then tighten sections 5–6. These sections need to show clearly how much work went into making the result causal: the comparison design, the placebo tests, the robustness checks, and the problems we found and fixed.
2. **Example-closure chart** (section 7): one closure (e.g. Miami 6268, Nov 2025, or Fresno 945, Feb 2026) showing the closed store's liquidation spike and its neighbors' sales vs the comparison.
3. **Bridge the store types to the closures** (section 4, nice to have): which clusters the 33 closures came from, and how many were isolated.
4. **Refresh EDA numbers without August 2026:** the "2026 down 22%" figure is overstated because of the duplicated weeks.
5. **Value of a store and break-even** (section 9): check ODP's gross margin in the 10-K before using the 22%.
6. **External data and stakeholder slide** (section 10).
7. **Code hand-in:** this repo is the code submission. Slides **and** code must be handed in *before* the presentation. Canvas shows the assignment due **11/30/2026**, and we present on Dec 1. Confirm the hand-in deadline.
8. **Rehearse once with a timer:** 20 minutes with four speakers is tight. Q&A follows (5–10 min).

## Data issues everyone should know

| Issue | Effect | Handled |
|---|---|---|
| **Aug 2026 duplicated:** weeks of Aug 10, 17, 31 are exact copies of July weeks; Aug 24 is about 66% copied (true in the raw data) | Back-to-school 2026 unusable; 2026-vs-2025 comparisons overstate the decline | Dropped in `closures/`; EDA figures still need it |
| **Revenue = units × posted national price** (99.9% of rows; prices identical across stores) | No store-level prices or promotions; clearance discounts invisible, so liquidation revenue is overstated | Units used for liquidation; noted |
| **Tracking gaps:** 9 CA stores vanished from the feed in Dec 2025, 7 returned Apr 2026; 2 dropped stores are still open | A store disappearing from the feed ≠ a closure | Closures verified (`closures/02`–`05`) |
| **Store-level product "stops" unreliable:** about 39% of confident stops resume selling later | Can't measure store-level delistings; product exits are chain-wide decisions | Reason for the pivot to closures |
| **Most product rows are 1 unit a week** | Product-level effects are too noisy to measure | — |

## Context and findings behind the pivot (for the data section and Q&A)

- **Product introductions and exits:**
  - Exits happen chain-wide and at the same time across stores (median spread about 2.5 weeks), with no state pattern.
  - Only about 12% of introductions are true replacements of an exiting product.
  - New products reach stores within 1–2 weeks of each other, too close together to measure their effect on total sales.
  - A new product's sales can be forecast well only after its first 4–8 weeks (R² 0.74–0.83).
- **Sales-tax holidays (TX, FL vs CA):**
  - No measurable lift.
  - A naive TX-vs-CA comparison shows +37%, but that's a school-calendar artifact.
  - Useful as a methods example of why comparisons need to be built carefully.
- **Store clusters** (Yang): weak separation (silhouette 0.19). Store type explains exposure to discontinued products, not stores' own introduction or exit behaviour.

This exploratory work is on Sai's machine (`verification/`, not in the repo). Ask if you need a specific number or chart.

**Business sources** found during research (check before citing on a slide):
- [ODP Q2 2025 results](https://www.theodpcorp.com/news-releases/news-release-details/odp-corporation-announces-second-quarter-2025-results)
- [ODP Q3 2025 results](https://www.barchart.com/story/news/35916000/the-odp-corporation-announces-third-quarter-2025-results)
- [Atlas take-private, Dec 2025](https://www.willkie.com/news/2025/12/atlas-holdings-completes-take-private-acquisition-of-the-odp-corporation-parent-of-office-depot)
- [ODP FY2024 10-K filing index](https://www.sec.gov/Archives/edgar/data/800240/000095017025027569/0000950170-25-027569-index.html)

## Course framing (from lecture 1 and the brief)

- **Rubric (100 points):**

  | Criterion | Points |
  |---|---|
  | Data evaluation | 10 |
  | Model design | 10 |
  | Model performance | 10 |
  | Application of course concepts | 20 |
  | Managerial relevance | 20 |
  | Presentation | 30 |

- **Required content:** exploration; data quality; one course challenge (ours: assortment and network structure, via demand transfer from closures); modeling; results; managerial implications; external data to acquire; affected stakeholders.
- **Course concepts to name:** demand transfer and recapture, twin and comparison stores (geo-testing), before/after comparisons with controls, placebo tests, cannibalization.

## Repository layout

| Path | What it is |
|---|---|
| [`closures/`](closures/README.md) | **Main analysis:** closure verification, recapture model, liquidation. Run order `01 → 03 → 04 → 06 → 07`. |
| `scripts/` | Yang's data-cleaning, EDA and clustering pipeline (01–10) |
| [`EDA_README.md`](EDA_README.md) | Guide to Yang's EDA: comp-store set, setup, script list |
| `06_data_dictionary.py` | Builds the data dictionary |

**Data:** not in the repo; get it from the team Drive. The closures scripts expect Yang's cleaned store table at `analysis/data/full_clean/stores_clean.csv` and the raw course parquet folders (`products/`, `sales_weekly/`, `stores/`) at `data 2/` in the project root. `EDA_README.md` calls that folder `raw data/`; it's the same data under a different folder name.
