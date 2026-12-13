# Smart Canteen Food Waste Planner (ML-05)

**Project Code:** `ML-05` | **Focus:** Demand Forecast + Decision Analytics  
**Repository:** https://github.com/Poovarasan-hash/SMART-CANTEEN-FOOD-WASTE-PLANNER.git  
**Stack:** Python 3.12, pandas, scikit-learn, SciPy, Streamlit, Altair, ReportLab, pytest

## 1. Overview & Problem Statement
Campus canteens must decide prep quantities for each menu item before service (`Breakfast`, `Lunch`, `Snacks`) despite fluctuating demand across exam schedules, campus events, weather, and day-of-week patterns. Overproducing expensive perishables causes direct waste, whereas underproducing popular staples causes early stock-outs that censor true demand.

This repository delivers the full **ML-05** pipeline, manager-facing dashboard, CLI, automated requirement/acceptance test suite, and mandatory evidence report (`final_report.pdf`):
- **FR-01 Inventory Reconciliation**: Verifies `units_prepared = units_sold + leftover_units + documented_disposal_units`, flagging discrepancies.
- **FR-02 Baseline & ML Forecasting**: Compares a causal `SeasonalRollingBaseline` and a naive observed-sales model against censoring-aware ML models (`RandomForest_CensoringAware`, `GBR_CensoringAware`, `Ridge_CensoringAware`) on a strict chronological split.
- **FR-03 Safe Quantity Rules & Censoring**: Calibrates stock-out censoring using 2-day observer spot counts and applies Newsvendor critical-fractile sizing ($CF = s / (s + w)$).
- **FR-04 Three-Policy Cost Simulation**: Evaluates *Rolling Baseline Mean*, *Low-Waste Conservative (P25)*, and *Cost-Optimal Censoring-Aware ML* over the 7-day holdout horizon.
- **FR-05 Per-Item Uncertainty & Manager Overrides**: Provides conformalized `P10–P90` intervals and persistent manager manual overrides with rationale logging.
- **NFR-01 / NFR-02 / NFR-03**: Enforces configured shelf-life and `[min_batch, max_safe_prep]` caps (with **zero automated food-safety judgments**), declares explicit costs/assumptions/horizon, and supports manual closure day corrections.

## 2. Quick Setup

### Using `uv` (Recommended)
```powershell
uv venv .venv --python 3.12
uv pip install -r requirements.txt -e .
```

### Using `pip` or Conda
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -e .
# OR: conda env create -f environment.yml
```

## 3. Running the Pipeline, Tests, CLI, and Dashboard

```powershell
# 1. Execute full data prep, EDA, modeling, simulation, and AT-01..AT-03
.venv\Scripts\python.exe -m canteen_planner run-all --regenerate-raw

# 2. Generate final_report.pdf (all 8 mandatory SRS Section 12 chapters)
.venv\Scripts\python.exe -m canteen_planner build-report

# 3. Run full requirement & acceptance test suite (pytest)
.venv\Scripts\python.exe -m pytest -v

# 4. Launch manager-facing Streamlit dashboard
.venv\Scripts\streamlit.exe run app/dashboard.py
```

### Useful CLI Commands for Live Mentor Variations (CP-5 / AT-02 / AT-03)
```powershell
# Forecast upcoming planned event day (2026-10-15) vs. cancelled event (AT-02)
.venv\Scripts\python.exe -m canteen_planner forecast --date 2026-10-15 --event 1
.venv\Scripts\python.exe -m canteen_planner forecast --date 2026-10-15 --event 0

# Live shortage penalty & strict 1-slot perishability sweep (AT-03 / CP-5)
.venv\Scripts\python.exe -m canteen_planner forecast --date 2026-10-13 --shortage-mult 2.0 --strict-perishable

# Persist a manager override (FR-05) or manual closure correction (NFR-03)
.venv\Scripts\python.exe -m canteen_planner override --date 2026-10-14 --slot Lunch --item VEG_THALI --qty 180 --reason "Department seminar"
.venv\Scripts\python.exe -m canteen_planner mark-closure --date 2026-09-19 --closed true --reason "Utility outage"
```

## 4. Repository Structure & Mandatory Artifacts
- `config/team_config.json` & `config/item_cost_matrix.json` — Team metadata, cost matrix, and shelf-life rules.
- `data/raw/` — Immutable synthetic daily log (`canteen_daily_log_raw.csv`), 2-day spot counts (`spot_counts_2days.csv`), `event_calendar.csv`, `closure_overrides.csv`.
- `data/processed/` — `reconciled_ledger.csv`, `cleaning_log.json`, `manager_overrides.csv`.
- `data/DATA_MANIFEST.md` & `data/manifest.json` — Dataset provenance and CC0-1.0 synthetic license statement.
- `src/canteen_planner/` — Modular forecasting, reconciliation, EDA, optimization, simulation, acceptance, report builder, and CLI package.
- `app/` — Multi-page Streamlit manager web app (`dashboard.py`, `components/`, `services/`, `pages/`).
- `models/demand_model_v1.joblib` & `models/demand_model_v1_meta.json` — Saved model artifact.
- `reports/` — `results_table.csv`, `holdout_errors.csv`, `holdout_errors_by_item.csv`, `scenario_simulation.csv`, `cost_assumptions.csv`, `acceptance_test_logs.json`, `acceptance_test_evidence.md`, `figures/*.png`.
- `docs/` — `T1_problem_definition_and_traceability.md`, `T3_eda_and_validity.md`, `experiment_journal.md`, `checkpoint_evidence_CP1_to_CP5.md`, `ai_usage_disclosure.md`.
- `final_report.pdf` — Compiled 8-section final technical report.

## 5. 3-to-5 Minute Demonstration Outline
1. **Problem & Data Audit (60s)**: Show `data/DATA_MANIFEST.md` and **Sales Audit & Closures** page (`334` exact reconciliations, `1` documented disposal, `1` flagged mismatch, `168` censored services, and `2026-09-19` manual closure correction).
2. **Forecasting & Censoring Proof (60s)**: Show **Accuracy & Checks** page (`RandomForest_CensoringAware` MAE `21.66` vs. `SeasonalRollingBaseline` `24.79` vs. naive observed-sales `-23.09` bias; `85.71%` conformal `P10–P90` interval coverage).
3. **Three-Policy Savings & Disclosures (60s)**: Show **Cost Policy Simulator** page (`INR 43,763` vs. `INR 54,050` baseline = `19.03%` savings over 7-day holdout, with full `NFR-02` cost/horizon disclosures).
4. **Live Mentor Variation & Override (60s)**: On **Daily Prep & Overrides**, toggle `2026-10-15` event cancelled (`AT-02`), adjust Shortage Penalty & Strict Single-Slot Shelf Life (`AT-03`/`CP-5`), and submit a manager override (`FR-05`) showing `NFR-01` batch-cap guardrail validation.
