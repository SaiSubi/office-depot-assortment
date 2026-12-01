# Office Depot: what is each store worth to the network?

Retail Analytics (MGMTMSA 440, UCLA Anderson, Fall 2026), group project code.
Team: Sai Subramanian, Avijit Das, Yang Liu, Zichen Qiu (Billy).

**Question.** When Office Depot closes a store, how much of its sales does the company keep in its other stores nearby? That share sets what a store is actually worth to the network.

**Why now.** ODP's *Optimize for Growth* plan (Feb 2025) shrinks the retail footprint through 2028 (869 → 822 stores in 2025), and Atlas Holdings took the company private in Dec 2025. Every closure trades rent and labor savings against lost sales. We measure the lost-sales side.

**Course challenge.** Assortment and network structure, through demand transfer (recapture) from store closures.

## Headline results

| Result | Value | Where |
|---|---|---|
| Share of a closed store's sales recaptured by its 5 nearest stores (within 20 mi), 3–6 months after closing | **≈30% (26–35%)**: 35% vs same-metro stores (95% range 17–52%), 26% vs same-state stores | `closures/output/06_main.csv`, `06_headline.txt` |
| Share that leaves the store network (online, B2B, competitors, or no purchase; we can't see which) | 65–75% | |
| Nearest store alone | ≈16%; the total levels off by the 4th–6th nearest store | `closures/output/06_rank.png` |
| Isolated closures (nearest store 21–24 mi away) | ≈0% | `closures/README.md` |
| Closing sale | Starts ≈9 weeks before, peaks at ≈2.9× normal units, sells ≈9 extra weeks of volume | `closures/output/07_liquidation.txt` |
| Worked example: Fresno #945 (closed Feb 2026) | Its 3 neighbors kept 28% of its sales | `closures/output/08_example_945.csv` |
| Store value to the network | ≈ sales × (1 − recapture). At ≈22% gross margin, closing a store with neighbors pays off only if its avoidable fixed costs exceed ≈15% of its sales | Deck, slide 13 |

Validity checks: no gain before the closure (+1%), fake closures at open stores average ≈0 (+4%, 200 runs), and the estimate stays at 26–38% across robustness checks (state comparison, units, 3 stores, 15-mile cap, without Houston, without thin metros); leaving out one closure at a time gives 19–44%. Method, checks and limitations: [`closures/README.md`](closures/README.md).

## Repository layout

| Path | What it is | Deck section |
|---|---|---|
| [`scripts/`](scripts/EDA_README.md) | Data quality, cleaning, comp-store tables, EDA and store clustering (01–10) | Data & data quality, store types |
| [`closures/`](closures/README.md) | **Main analysis:** closure verification, recapture regression, liquidation, worked example (01–08) | Closures, model design, model performance, results |
| [`verification/`](verification/README.md) | Supporting checks and ideas we tested before choosing closures (duplicate weeks, product exits, tax holidays, promotions, earlier recapture designs) | Data quality, Q&A backup |
| `deliverables/` | EDA deck and report on product introductions and exits | Background |
| `requirements.txt` | Python packages | |

## How to reproduce

1. **Python 3.12** and the packages: `pip install -r requirements.txt` (pandas 3 is required)
2. **Data** (not in the repo; course data from the team Drive). Put the three raw parquet folders at the project root:

   ```
   raw data/
     products/      part-*.parquet
     stores/        part-*.parquet
     sales_weekly/  part-*.parquet   (30 files, 30.1M rows)
   ```

   The nested layout of the course download (`products/products/part-*.parquet`) also works.
3. **Cleaning and EDA**, from the project root (writes `analysis/data/`, git-ignored):

   ```
   python scripts/01_combine_parquet.py
   python scripts/02_dq_sales.py
   python scripts/03_dq_stores.py
   python scripts/04_dq_products.py
   python scripts/05_build_comp_tables.py
   python scripts/07_product_typology.py
   python scripts/08_eda.py
   python scripts/09_store_clusters.py
   python scripts/10_cluster_stress_test.py
   ```

4. **Closure analysis** (needs `analysis/data/full_clean/stores_clean.csv` from step 3 and `raw data/`):

   ```
   python closures/01_store_week_panel.py
   python closures/03_closure_events.py
   python closures/04_closure_vs_tracking_gap.py
   python closures/06_recapture.py            # main result, about 25 min with all checks
   python closures/07_liquidation.py
   python closures/08_example_closure.py 945  # Fresno worked example
   ```

   `02_locator_check.py` and `05_wayback_dates.py` query the web; their cached results (2026-11-24 and 2026-11-26) are in `closures/output/`, so they don't need to be re-run.

All result files used in the deck are committed in `closures/output/`, so the numbers can be checked without the data.

## Data issues and how we handled them

| Issue | Effect | Handling |
|---|---|---|
| **Aug 2026 duplicated:** weeks of Aug 10, 17, 31 are exact copies of July weeks; Aug 24 is ≈66% copied (true in the raw data) | Back-to-school 2026 unusable; 2026-vs-2025 comparisons overstate the decline | Dropped from the closure analysis (`verification/v13_duplicate_weeks.py`) |
| **Revenue = units × posted national price** on 99.9% of rows | No store-level prices or promotions; clearance discounts invisible, so liquidation revenue is overstated | Liquidation measured in units |
| **Tracking gaps:** 9 CA stores vanished from the feed in Dec 2025, 7 returned Apr 2026 | A store leaving the feed ≠ a closure | Every closure verified: liquidation spike, store locator, Wayback Machine, news (`closures/02`–`05`) |
| **Store-level product stops unreliable:** ≈39% of confident stops sell again later | Store-level delistings can't be measured; product exits are chain-wide | Reason we moved from product exits to store closures (`verification/v1`–`v5`) |
| **Stores join the feed at different times** | Uneven panels | Comp set: 227 stores observed for all 88 weeks (Feb 2025 – Oct 2026) |

## Limitations

- **Lost to the store network ≠ lost to ODP.** Online, BOPIS, B2B and competitor shifts are invisible in store sales data.
- **Closures weren't random.** Closed stores were weaker (≈0.74× their state's average) and closed mostly at lease end; results describe closing stores like these.
- **One average rate.** With 30 closures we can't split recapture by distance or number of neighbors, beyond showing isolated closures keep ≈0%.
- **Revenue at list price;** the long-run period (27+ weeks) still carries some placebo drift and is not reported as a headline.

## Sources (business context)

- [ODP Q2 2025 results](https://www.theodpcorp.com/news-releases/news-release-details/odp-corporation-announces-second-quarter-2025-results)
- [ODP Q3 2025 results](https://www.barchart.com/story/news/35916000/the-odp-corporation-announces-third-quarter-2025-results)
- [Atlas take-private, Dec 2025](https://www.willkie.com/news/2025/12/atlas-holdings-completes-take-private-acquisition-of-the-odp-corporation-parent-of-office-depot)
- [ODP FY2024 10-K filing index](https://www.sec.gov/Archives/edgar/data/800240/000095017025027569/0000950170-25-027569-index.html)
