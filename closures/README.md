# Store closures: how much of a closed store's sales does Office Depot keep?

**Question.** When Office Depot closes a store, how much of that store's sales moves to its other stores nearby, and how much leaves the store network (to officedepot.com, B2B delivery, competitors, or nowhere)?

**Why it matters.** ODP's *Optimize for Growth* plan (Feb 2025) shrinks the retail footprint through 2028: 869 → 822 stores in 2025, and the company was taken private by Atlas Holdings in Dec 2025. Every closure trades rent and labor savings against lost sales. This analysis measures the lost-sales side.

## Headline

| Period (weeks relative to the closed store's sales collapse) | Recapture, compared with the same metro | Recapture, compared with the same state |
|---|---|---|
| Liquidation (−10 to −1) | 15% (1–28%) | 18% (6–30%) |
| Hangover (0 to 12) | 25% (9–40%) | 23% (10–35%) |
| **Steady state (13 to 26)** | **35% (17–52%)** | **26% (11–41%)** |
| Long run (27+) | 37% (18–55%)\* | 38% (21–54%)\* |

Share of the closed store's weekly sales that shows up in its 5 nearest stores within 20 miles. 30 closures; 95% ranges from 200 placebo runs.
\*The long-run row still carries about +6–8% bias in the placebo test, so treat it as indicative only.

- **About a quarter to a third of a closed store's sales stays with Office Depot's stores once things settle (about 3 months after closing). About two thirds leaves the store network.** We can't see whether it goes online, to B2B, or to competitors.
- **Recapture spreads out.** The nearest store alone picks up about 16%, and it levels off by about the 4th–6th nearest store (`output/06_rank.png`).
- **Isolated closures keep almost nothing.** For Napa, Porterville and Brooksville the only store left is 21–24 miles away. Adding them (the 25-mile cap) drags the average down to 9–17%; without them, the 25-mile result matches 20 miles.
- **Neighbors don't lose sales during the clearance sale.** They start gaining about 15% of the closed store's sales during its last 10 weeks, as its shelves empty.
- **The closing sale:** it starts about 9 weeks before collapse, peaks at about 2.9× normal units, and sells about 9 extra weeks of normal volume. Customers stock up (`output/07_liquidation.txt`).

## Data and closure list

- **Source:** weekly sales by store and product, rolled up to store × week revenue (`01`). The analysis uses Feb 3, 2025 – Oct 5, 2026.
- **Data problems handled:**
  - **August 2026 is dropped.** The weeks of Aug 10, 17 and 31 are exact copies of July weeks, and Aug 24 is about 66% copied (`../verification/v13_duplicate_weeks.py`).
  - **Revenue = units × the posted national price** on 99.9% of rows, so clearance discounts are invisible and liquidation revenue is overstated. `07` uses units for that reason.
  - **The feed has tracking gaps.** Nine California stores vanished in Dec 2025; seven returned in Apr 2026.
- **Which stops are real closures** (`02`–`05`): 35 stores stop reporting. 33 are verified closures:
  - they're gone from ODP's store locator (2 still listed = feed drops, excluded);
  - 25 of the 27 with enough history show a liquidation sales spike or furniture sell-off, vs 0 of 9 known tracking gaps and 2% of open stores at fake dates;
  - Wayback Machine dates and 3 news reports agree.
- **Closures in the model:** 30 have at least one store within 20 miles. 25 contribute steady-state weeks and 23 contribute long-run weeks. Chained closures in the same metro count fully.

## Method: one pooled regression over all closures (`06_recapture.py`)

```
log(revenue_st) = a_s + g_{metro(s),t} + R_liq·X_liq + R_hang·X_hang + R_steady·X_steady + R_long·X_long + e_st

X_b,st = sum over closures o whose catchment contains store s of  d_o · 1[week t is in period b after o]
d_o    = closed store's normal weekly sales / combined normal weekly sales of its catchment
```

In plain terms: **log(store's sales this week) = its usual level + its metro's swing that week + recapture boost + noise**. The boost for each of the 5 nearest stores is `R × dose`. Adding those boosts up in dollars gives `R × the closed store's sales`, so **R is the recapture share**.

| Choice | What we did | Why |
|---|---|---|
| Catchment | 5 nearest same-state stores within 20 miles. The 6th–8th nearest are a buffer, dropped from 10 weeks before to 52 weeks after the closure. | The rank chart levels off around 4–6 stores. The buffer keeps stores that might gain a little out of the comparison. |
| Comparison | One week effect per metro (11 metros + rest of each state). State × week is the alternative. | Metros drift ±10–25% against their state over the period (Houston −17% → +9%). The metro version can absorb some recapture where most of a metro is near closures (Houston, Austin, Orlando, Jacksonville), so the two versions bracket the truth. |
| Outcome | Log revenue | Week effects act as percentages for big and small stores alike. An earlier version (revenue ÷ store baseline) gave catchment stores a pre-decline baseline and showed +10% fake drift; logs remove it. |
| Baseline | Each store's weeks up to 11 before the closure | Before liquidation starts (median 9 weeks before) |
| Chained closures | A store's doses from several closures add up | Metro closures come about 20 weeks apart (Houston 663 → 17 → 61), so one-closure-at-a-time matching kept only 5 events (`../verification/closures/c11_recapture_v2.py`) |
| Uncertainty | **Placebo (randomization inference).** Each real closure gets a fake twin: a random open store in the same metro, 10+ miles away, same date, same catchment and dose rules. Fake effects are estimated alongside the real ones, 200 times. 95% range = R ± 1.96 × sd(fake). | Few closures, overlapping catchments and metro-level correlation make clustered standard errors unreliable (only 14 metro groups). The fake average also checks for bias. |

**Key assumption:** every closure transfers the same share of its sales to its catchment, whether it has 1 or 5 neighbors and whether they're 2 or 18 miles away. Within a catchment the share is split by store size, not distance. With 30 closures (20 of them with a full 5 neighbors), splitting by distance or neighbor count would give ranges of ±35–40 points, so we report the average plus the isolated-closure extreme.

## Validity checks (all in `output/06_headline.txt`)

| Check | Result |
|---|---|
| Pre-trend: weeks −20 to −11 vs a ≤ −21 baseline (should be 0) | +1.3% (metro), +0.8% (state) |
| Fake-closure average at steady state (should be 0) | +3.6% (metro), −0.2% (state) |
| Leave each closure out (steady state) | 19–44% (metro), 11–38% (state) |
| Without all 6 Houston closures | 37% / 29% |
| Without thin metros (Austin, Jacksonville, Orlando) | 38% / 39% |
| 3 nearest stores only | 27% / 23% |
| Units instead of revenue | 30% / 26% |
| 15-mile cap | 33% / 23% |

## Limitations

- **Lost to the store network ≠ lost to ODP:** we can't see online, BOPIS or B2B recapture, or which competitor gained.
- **Closures weren't random:** closed stores were weaker (about 0.74× their state's average) and closed mostly as leases ended. The result describes "closing a store like these."
- **The single average rate is an approximation.** Recapture probably falls with distance, and we can only show the extremes (isolated ≈ 0%).
- **Revenue is valued at list price.** The long run carries some residual drift.

## Files

| Script | Output | Notes |
|---|---|---|
| `01_store_week_panel.py` | `01_store_week.parquet`, `01_store_week_grp.parquet` | From the raw `raw data/` parquet (about 1 min; git-ignored, rebuilt by this script) |
| `02_locator_check.py` | `02_locator_check.csv` | Web fetch; cached result from 2026-11-24 |
| `03_closure_events.py` | `03_closure_events.csv`, `03_closed_rr_paths.csv` | Closure week, liquidation onset, neighbors |
| `04_closure_vs_tracking_gap.py` | `04_signals.csv`, `04_summary.txt`, `04_closure_vs_gap_paths.png` | Real closure vs feed gap |
| `05_wayback_dates.py` | `05_wayback.csv` | Internet Archive dates; cached result from 2026-11-26 |
| `06_recapture.py` | `06_main.csv`, `06_pretrend.csv`, `06_loo.csv`, `06_sensitivity.csv`, `06_rank.csv/png`, `06_curve.csv/png`, `06_headline.txt` | **Main result** (about 25 min with all checks) |
| `07_liquidation.py` | `07_liquidation.csv/txt` | Closing-sale timing and stock-up, in units |
| `08_example_closure.py` | `08_example_945.csv` | Worked example for the deck: the same comparison done by hand for one closure (`python 08_example_closure.py 945` → Fresno, 28% steady state). Illustration only; `06` is the result |

**Run order:** `01 → 03 → 04 → 06 → 07 → 08`. `02` and `05` query the web; their cached results are committed, so skip them. Inputs: `../analysis/data/full_clean/stores_clean.csv` (built by `../scripts/03_dq_stores.py`) and `../raw data/` (raw sales); both are git-ignored (see the main README for setup).

[`../verification/`](../verification/README.md) holds the exploratory work behind these choices: earlier recapture designs (c03, c11, c12), the drift investigation (c13, c14), tax holidays, and the product-level checks.
