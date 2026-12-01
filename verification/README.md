# Verification and exploration

Supporting work behind the main analysis. **The final results are in [`../closures/`](../closures/README.md);** nothing here is needed to reproduce them. These scripts show how we checked the data, which project ideas we tested, and why we moved from product introductions and exits to store closures.

Scripts read the same inputs as the main analysis (`../raw data/` and `../analysis/data/`) and write to their own `output/` folder. Parquet outputs are git-ignored, as is `output/replacement_pairs_yang_rule.csv` (12 MB; rebuilt by `v8`).

| Folder / scripts | Question | What we found |
|---|---|---|
| `v1`–`v5` | Does the EDA setup hold up from the raw data? Are store-level product stops real? | Comp tables match a raw rebuild. About 39% of confident store-level stops sell again later (placebo cut at week 60), so store-level delistings can't be measured; exits are chain-wide and synchronized. |
| `v6`–`v9` | How sensitive are the intro / exit types to the 25% rule? How many intros replace an exit? | Intros are robust to the threshold, exits are not. Only about 12% of intros are true replacements. |
| `v10`–`v12` | Can new-product sales be forecast? Is the staggered rollout measurable? | Poor at launch (R² ≤ 0.17), good after 4–8 weeks (R² 0.74–0.83). Rollouts span only 1–2 weeks, too short to measure incrementality. |
| `v13` | Are any weeks copied? | Weeks of Aug 10, 17, 31 2026 are exact copies of July weeks; Aug 24 is about 66% copied. Dropped in `closures/`. |
| `ideas/` (`i1`–`i8b`) | Other candidate projects: closures (first pass), price and promotions, store variation, the 2026 decline, ink/printer cross-sell, TPR lift, promo pull-back, localization | Closures were the strongest natural experiment. Prices are national (no store-level variation); the 2026 decline is category-driven; localization is weak ("large assortment, little local variation"). |
| `store_variation/` | How much do comp stores differ in revenue? | Median $3.2M/yr, p10–p90 $2.35–4.14M; store table has no size, rent or format fields. |
| `tax_holiday/` (`th0`–`th8`) | Do TX/FL sales-tax holidays lift sales vs CA? | No measurable lift. A naive TX-vs-CA comparison shows +37%, which is a school-calendar artifact. Used as a methods example and for a geo-test minimum-detectable-effect calculation. |
| [`closures/`](closures/README.md) (`c00`–`c14`) | Earlier recapture designs | One-closure-at-a-time designs failed (chained closures, metro drift); the pooled regression's placebo drift was traced to baseline scaling, which led to the log model in `../closures/06`. |
