# Data & Source Manifest (ML-05)

- **Dataset Source**: Transparent synthetic campus canteen daily log (`42` days / 6 weeks) + 2 days of observed mid-service spot counts (explicitly permitted by SRS Section 05).
- **License / Permission**: `CC0-1.0` — generated deterministically inside this repository (`seed=20261005`), containing zero personal/PII data.
- **Raw Immutable Records**:
  - `data/raw/canteen_daily_log_raw.csv` (336 rows) — kept untouched after generation; all schema cleaning and reconciliation are written to `data/processed/`.
  - `data/raw/spot_counts_2days.csv` (9 censored sell-out spot-count observations across 2 days).
  - `data/raw/event_calendar.csv` (49 days covering historical window + 7-day planning horizon).
  - `data/raw/closure_overrides.csv` (manual closure correction log per NFR-03).
- **Minimum SRS Schema Coverage**:
  `service_date`, `meal_slot`, `item_id`, `units_prepared`, `units_sold`, `leftover_units`, `price_band`, `event_flag`, `day_type`.
- **Documented Data Audit Cases**:
  - Row `10`: Documented serving spill disposal (`documented_disposal_units = 3`) verifying `prepared = sold + leftover + documented_disposal`.
  - Row `25`: Intentional +4 unit discrepancy demonstrating FR-01 reconciliation audit flagging.
  - Row `42`: Missing `leftover_units` (`NaN`) demonstrating deterministic cleaning log & imputation tracking.
  - Rows `5` and `17`: Raw casing/whitespace and `YYYY/MM/DD` date format inconsistencies cleaned during T2 preprocessing.
  - `2026-09-19`: Unusual utility maintenance outage day corrected via `closure_overrides.csv` (NFR-03).
  - `2026-10-01`: **Genuinely surprising demand day** (Section 08) — unexpected monsoon cloudburst + unannounced hackathon spillover driving a surge in hot snacks & biryani while depressing cold beverages.
