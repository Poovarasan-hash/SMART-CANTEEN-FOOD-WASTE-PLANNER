# T1 — Problem Definition & Requirement Traceability (ML-05)

## 1. One-Page Use Case
- **Project**: Smart Canteen Food Waste Planner (`ML-05`)
- **Problem Statement**: *How much of each menu item should a campus canteen prepare to reduce waste without causing frequent stock-outs?*
- **Decision User**: Campus Canteen Manager / Kitchen Supervisor planning prep batches prior to each service slot (`Breakfast`, `Lunch`, `Snacks`).
- **Operational Context**: Demand shifts with academic exam schedules, weather conditions, campus events, day-of-week patterns, and menu price/popularity. Overproducing expensive perishable dishes (e.g., *Chicken Dum Biryani*, *Paneer Makhani Rice Bowl*, *Fresh Cut Fruit Cup*) directly incurs high food waste cost, whereas underproducing affordable staples (*Idli-Vada Combo*, *Mini Veg Thali*, *Samosa Plate*) creates early stock-outs and lost student meals.

## 2. Target, Output Definition & Exclusions
- **Forecast Target**: Unconstrained next-service item demand $\hat{D}_{i,t,s}$ (units) for item $i$ on `service_date` $t$ and `meal_slot` $s$, paired with lower/median/upper prediction intervals ($q_{10}, q_{50}, q_{90}$).
- **Decision Output**: Recommended prep quantity $Q^*_{i,t,s}$ (integer units) derived from cost-aware Newsvendor critical fractile rules, capped by configured food-safety / shelf-life bounds, alongside an interactive manager override option and expected waste vs. lost-sales cost breakdown.
- **Explicit Exclusions (SRS Section 04 & NFR-01)**:
  - **No automated food-safety judgments**: The system does not assess bacterial spoilage, storage temperature, or hygiene compliance. It enforces only human/mentor-configured shelf-life slot caps, non-carryover flags, and max batch ceilings.
  - **No supplier procurement / nutrition planning**: Scope stops at prep quantity recommendations and waste/shortage cost simulation.

## 3. Requirement Traceability Matrix

| Req ID | Requirement Summary | Design / Code Component | Verification Test / Evidence |
| :--- | :--- | :--- | :--- |
| **FR-01** | Check `prepared = sold + leftover` when no other disposal is documented | `src/canteen_planner/reconciliation.py` (`reconcile_inventory_ledger`) | `tests/test_requirements.py::test_fr01_reconciliation_and_disposal`, `data/processed/reconciled_ledger.csv` |
| **FR-02** | Build seasonal/rolling baseline and candidate ML demand models | `src/canteen_planner/modeling.py` (`RollingSeasonalBaseline`, `train_and_evaluate_models`) | `tests/test_requirements.py::test_fr02_baseline_and_candidate_models`, `reports/results_table.csv` |
| **FR-03** | Estimate safe quantity rules and document stock-out censoring | `src/canteen_planner/modeling.py` (censoring uplift), `src/canteen_planner/optimizer.py` (`recommend_prep_quantities`) | `tests/test_requirements.py::test_fr03_safe_quantity_and_censoring`, `reports/holdout_errors.csv` |
| **FR-04** | Simulate waste cost and lost-sales cost under three policies | `src/canteen_planner/simulator.py` (`simulate_three_policies`) | `tests/test_requirements.py::test_fr04_three_policy_cost_simulation`, `reports/scenario_simulation.csv` |
| **FR-05** | Present per-item uncertainty and a manager override feature | `src/canteen_planner/modeling.py` (P10/P50/P90), `src/canteen_planner/overrides.py`, `app/dashboard.py` | `tests/test_requirements.py::test_fr05_uncertainty_and_manager_override` |
| **NFR-01** | Never optimize costs by ignoring food-safety or stock-life constraints | `src/canteen_planner/optimizer.py` (`apply_food_safety_guardrails`) | `tests/test_requirements.py::test_nfr01_shelf_life_and_safety_guardrails` |
| **NFR-02** | Every savings estimate must declare costs, assumptions, and time horizon | `src/canteen_planner/simulator.py` (`build_cost_assumption_disclosure`) | `tests/test_requirements.py::test_nfr02_declared_assumptions_and_horizon`, `reports/cost_assumptions.csv` |
| **NFR-03** | Allow manual correction of unusual closure days | `src/canteen_planner/overrides.py` (`save_closure_override`), `src/canteen_planner/reconciliation.py` | `tests/test_requirements.py::test_nfr03_manual_closure_day_correction` |
| **AT-01** | Best-selling item sells out early -> model does not equate observed sales to unconstrained demand | `src/canteen_planner/acceptance.py` (`run_at01_censoring_check`) | `tests/test_requirements.py::test_at01_censored_bestseller_uplift`, `reports/acceptance_test_logs.json` |
| **AT-02** | Planned event is cancelled -> prep advice responds to changed event feature | `src/canteen_planner/acceptance.py` (`run_at02_event_cancellation`) | `tests/test_requirements.py::test_at02_event_cancellation_response`, `reports/acceptance_test_logs.json` |
| **AT-03** | Mentor changes shortage penalty -> shows impact on quantity and expected cost trade-off | `src/canteen_planner/acceptance.py` (`run_at03_shortage_penalty_sensitivity`) | `tests/test_requirements.py::test_at03_shortage_penalty_tradeoff`, `reports/acceptance_test_logs.json` |
