# T3 — Exploratory Data Analysis & Validity Audit (ML-05)

## 1. Data Hygiene, Missingness & Reconciliation (FR-01 / NFR-03)
- **Total raw records processed**: `336`
- **Reconciled exact (`prepared == sold + leftover`)**: `334`
- **Reconciled with documented disposal**: `1`
- **Flagged reconciliation mismatches**: `1`
- **Stock-out censored observations**: `168` (`50.0%` of ledger)
- **Spot-count calibrated censoring uplift factor**: `1.45x`
- **Manual closure overrides applied (NFR-03)**: `['2026-09-19']` (8 rows excluded from demand modeling)
- **Missing values prior to deterministic cleaning**: `{"leftover_units": 1}`
- **Chronological sort verified**: `True`

## 2. Per-Item Summary Statistics (Active Service Days)
| item_id | item_name | meal_slot | price_band | active_services | avg_prepared | avg_sold | avg_leftover | avg_est_demand | std_est_demand | censored_days | censored_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHICKEN_BIRYANI | Chicken Dum Biryani | Lunch | High | 41 | 72.71 | 61.41 | 11.29 | 73.41 | 27.8 | 19 | 46.3 |
| COLD_COFFEE | Chilled Cold Coffee (Bottled) | Snacks | Medium | 41 | 73.44 | 65.61 | 7.83 | 82.44 | 33.81 | 23 | 56.1 |
| FRUIT_SALAD | Fresh Cut Fruit Cup | Snacks | High | 41 | 49.0 | 39.61 | 9.39 | 45.85 | 22.08 | 13 | 31.7 |
| IDLI_VADA | Idli-Vada Combo | Breakfast | Low | 41 | 105.02 | 93.44 | 11.59 | 113.73 | 47.59 | 20 | 48.8 |
| MASALA_DOSA | Masala Dosa | Breakfast | Medium | 41 | 81.9 | 77.24 | 4.59 | 99.49 | 32.41 | 29 | 70.7 |
| PANEER_BOWL | Paneer Makhani Rice Bowl | Lunch | High | 41 | 70.05 | 57.2 | 12.85 | 66.61 | 26.31 | 14 | 34.1 |
| SAMOSA_PLATE | Samosa Plate (2 pcs) | Snacks | Low | 41 | 116.32 | 110.71 | 5.71 | 142.68 | 45.75 | 27 | 65.9 |
| VEG_THALI | Mini Veg Thali | Lunch | Medium | 41 | 135.76 | 121.46 | 14.29 | 148.59 | 51.45 | 23 | 56.1 |

## 3. High-Demand Outlier Inspection (IQR Rule)
Detected `0` item-service observations above `Q3 + 1.5 * IQR`. Most correspond to scheduled campus events or the documented **surprising demand day (`2026-10-01`)**:

_No extreme upper-IQR outliers detected._

## 4. Grouping, Time Ordering & Leakage Risks
- **Grouping structure**: Observations are nested by `item_id` (8 items) and `meal_slot` (`Breakfast`, `Lunch`, `Snacks`) over daily `service_date`. Random row-level splits would leak same-day/future footfall shocks across items.
- **Train / Validation / Holdout strategy**: Strict chronological split by `service_date` (Days 1–28 Train, Days 29–35 Validation/Conformal Calibration, Days 36–42 Holdout Test).
- **Target & Feature Leakage Guard**: Post-service fields (`units_sold`, `leftover_units`, `units_prepared`, `sellout_progress_pct`, `is_censored`, `estimated_unconstrained_demand`) are strictly forbidden from feature vectors. All lag and rolling statistics are computed strictly causally (`shift(1)` on non-closed prior services).

## 5. Labelled Visualizations Generated
- `reports/figures/fig1_daily_demand_censoring_timeline.png`
- `reports/figures/fig2_item_waste_vs_censoring.png`
- `reports/figures/fig3_demand_by_daytype_and_weather.png`
