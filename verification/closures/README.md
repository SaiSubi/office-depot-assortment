# Closures: exploration history

**The final, cleaned analysis is in [`../../closures/`](../../closures/README.md).** This folder keeps the exploratory steps behind it:

| Scripts | What they tried | Outcome |
|---|---|---|
| c00–c02, c08, c09 | Panel, locator check, closure events, closure-vs-tracking-gap validation, Wayback dates | Moved to `closures/01`–`05` |
| c03–c07 | First recapture estimate: one closure at a time, distance bands, ratio comparison | Superseded: chained closures and metro drift biased it (Houston 663 = "870%") |
| c10 | Neighbor sales during liquidation | No loss; later confirmed in `closures/06` |
| c11 | One closure at a time with twins / synthetic control, metro ring vs far pool | Only about 5 closures had clean 26-week windows → abandoned |
| c12, c13 | Pooled regression with dose, on revenue ÷ store baseline | Fake closures drifted +10%; isolated-store and distance-cap tests |
| c14 | Baseline scaling vs log revenue | Found the drift's cause (pre-decline baselines) → log model adopted in `closures/06` |
