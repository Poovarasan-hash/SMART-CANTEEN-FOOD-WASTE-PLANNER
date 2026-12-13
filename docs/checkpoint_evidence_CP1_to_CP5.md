# Mentor Checkpoint Evidence Guide (CP-1 to CP-5)

This document maps each mandatory SRS Section 11 mentor checkpoint to reproducible commands, UI tabs, and generated artifacts.

| Checkpoint | Required Proof / Evidence | Where to Inspect / Run |
| :--- | :--- | :--- |
| **CP-1** | Verify inventory reconciliation (`FR-01`) and identify censored days | Run `python -m canteen_planner run-all`, inspect `data/processed/reconciled_ledger.csv`, `data/processed/cleaning_log.json`, or **Tab 3 (Reconciliation & Closures)** in Streamlit (`334` exact, `1` disposal, `1` flagged mismatch, `168` censored services). |
| **CP-2** | Approve event calendar and prohibit fabricated observed sales | Inspect `data/raw/event_calendar.csv` and `AT-01` checks (`observed_sales_not_fabricated: true`): `units_sold` remains strictly unmodified (`<= units_prepared`); censoring adjustments live exclusively in `estimated_unconstrained_demand`. |
| **CP-3** | Check baseline, forecast intervals (`P10–P90`), and by-item errors | Inspect `reports/results_table.csv`, `reports/holdout_errors_by_item.csv`, `reports/figures/fig4_baseline_vs_model_holdout.png`, and **Tab 4** in Streamlit (`RandomForest_CensoringAware` MAE `21.66` vs. Baseline `24.79`; interval coverage `85.71%`). |
| **CP-4** | Defend waste-vs-stock-out penalty choices (`FR-03`, `FR-04`, `NFR-02`) | Inspect `config/item_cost_matrix.json`, `reports/cost_assumptions.csv`, `reports/scenario_simulation.csv`, and **Tab 2** in Streamlit. Expensive perishables (`CHICKEN_BIRYANI`, `PANEER_BOWL`, `FRUIT_SALAD`) have `CF < 0.50` to avoid costly waste, whereas staples (`IDLI_VADA`, `SAMOSA_PLATE`, `VEG_THALI`) have `CF > 0.55` and `COLD_COFFEE` carries over across `3` slots (`CF = 0.789`). |
| **CP-5** | Vary perishability or penalty during live demonstration (`AT-03`) | Use CLI (`python -m canteen_planner forecast --date 2026-10-13 --shortage-mult 2.0 --strict-perishable`) or Streamlit sidebar sliders (**Shortage Penalty Multiplier**, **Waste Penalty Multiplier**, **Strict 1-Slot Perishability**) to show live quantity, critical fractile, and cost trade-off updates while NFR-01 safety caps hold. |
