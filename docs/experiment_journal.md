# Experiment Journal — ML-05 Smart Canteen Food Waste Planner

## Experiment Log

### Exp-01: Inventory Reconciliation & Censoring Calibration (`T2 / FR-01 / NFR-03`)
- **Dataset**: 6-week (42 days x 8 items = 336 service-item rows) synthetic campus canteen log (`seed=20261005`) plus 2 days of observed post-sellout spot counts (`2026-09-12`, `2026-09-26`).
- **Checks**:
  - `334` rows exact (`units_prepared == units_sold + leftover_units`).
  - `1` row reconciled with documented serving spill disposal (`documented_disposal_units = 3`).
  - `1` intentional `+4` unlogged discrepancy caught and flagged (`MISMATCH_FLAGGED`).
  - `1` missing `leftover_units` value repaired deterministically from `prepared - sold - documented_disposal`.
  - Manual closure override applied on `2026-09-19` (`8` rows excluded from active modeling per `NFR-03`).
- **Censoring Calibration**: `168` services (`50.0%`) hit stock-out (`leftover == 0`, `sold >= prepared`). Using the 2-day spot counts, calibrated censoring uplift factor = `1.45x` (blended with sell-out progress timing).

### Exp-02: Baseline vs. Censoring-Aware ML Models (`T4 / FR-02`)
- **Split**: Chronological by `service_date` — Train `216` rows, Validation/Conformal Calibration `56` rows, Holdout Test `56` rows (`2026-10-06` to `2026-10-12`).
- **Leakage Guard**: Verified zero post-service columns (`units_sold`, `leftover_units`, `units_prepared`, `sellout_progress_pct`, `is_censored`) in `MODEL_FEATURE_COLUMNS`.
- **Results (`reports/results_table.csv`)**:
  - `RandomForest_CensoringAware` (selected `demand_model_v1`): Val MAE `22.28`, Holdout MAE `21.66`, RMSE `26.50`, WAPE `21.60%`, Bias `-5.17`.
  - `GBR_CensoringAware`: Val MAE `23.70`, Holdout MAE `23.21`, WAPE `23.14%`.
  - `Ridge_CensoringAware`: Val MAE `28.72`, Holdout MAE `23.70`, WAPE `23.63%`.
  - `SeasonalRollingBaseline`: Val MAE `26.73`, Holdout MAE `24.79`, WAPE `24.72%`.
  - `Naive_ObservedSales_GBR` (unadjusted observed sales): Holdout MAE `31.20`, Bias `-23.09` — confirms severe systematic under-prediction when ignoring stock-out censoring (`AT-01`).
- **Uncertainty Calibration**: Conformalized Quantile Regression (`cqr_margin = 6.96`) achieved **85.71%** empirical coverage on untouched holdout `P10–P90` intervals (nominal target 80%).

### Exp-03: Three-Policy Cost Simulation (`FR-04 / NFR-02`)
- **Horizon**: `2026-10-06` to `2026-10-12` (`7` active days, `56` item-services, `INR`).
- **Simulated Penalty Costs (Waste + Lost Sales)**:
  1. `Rolling Baseline Mean`: `INR 54,050` (`INR 25,530` waste + `INR 28,520` lost sales; `87.20%` fill rate).
  2. `Low-Waste Conservative (P25)`: `INR 67,628` (`INR 5,158` waste + `INR 62,470` lost sales; `71.12%` fill rate).
  3. `Cost-Optimal Censoring-Aware ML (Newsvendor + NFR-01 Guardrails)`: `INR 43,763` (`INR 17,309` waste + `INR 26,454` lost sales; `89.00%` fill rate) — **INR 10,287 (`19.03%`) savings vs. Baseline** and **INR 18,112 savings vs. Historical Practice (`INR 61,875`)**.

### Exp-04: Notable Iteration Fix (Data Fixture & Tree Leaf Tuning)
- **Observation 1**: Visual check of `fig2` initially caught row 5 (`SAMOSA_PLATE`) accidentally given `" lunch "` in the synthetic cleaning fixture, splitting it into two slot buckets. Fixed fixture to row 4 (`CHICKEN_BIRYANI`, whose true slot is `Lunch`), restoring 8 unique item bars cleanly.
- **Observation 2**: Added a fourth training event day (`2026-09-05`, Freshers Orientation Fair) and lowered tree `min_samples_leaf` from `4`/`5` to `2` so `event_flag` effects generalize across menu items (`AT-02` net prep reduction `30` units when `2026-10-15` hackathon is cancelled).
