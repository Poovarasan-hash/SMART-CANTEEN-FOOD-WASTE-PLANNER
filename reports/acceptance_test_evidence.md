# Acceptance Test Evidence (AT-01, AT-02, AT-03)

- **Executed At**: `2026-12-13T18:33:17`
- **Model Artifact**: `demand_model_v1` (`RandomForest_CensoringAware`)
- **Overall Status**: **PASS**

## AT-01: Best-Selling Item Early Sell-Out & Censoring
- **Status**: **PASS**
- **Checks**: `{"observed_sales_not_fabricated": true, "unconstrained_demand_gt_observed_sales": true, "censoring_aware_pred_gt_naive_observed": true}`
- **Summary Metrics**: `{"bestseller_items": ["VEG_THALI", "SAMOSA_PLATE", "IDLI_VADA"], "censored_bestseller_rows": 70, "mean_observed_sold": 124.64, "mean_est_unconstrained": 171.14, "mean_naive_observed_pred": 120.87, "mean_censoring_aware_pred_p50": 156.31}`

## AT-02: Planned Event Cancellation (`2026-10-15`)
- **Status**: **PASS**
- **Summary**: `{"total_pred_with_event": 920.6, "total_pred_cancelled": 894.0, "total_prep_qty_with_event": 962, "total_prep_qty_cancelled": 932, "net_prep_reduction_units": 30}`

| item_id | meal_slot | pred_p50_event | recommended_prep_qty_event | pred_p50_cancelled | recommended_prep_qty_cancelled | forecast_delta | prep_qty_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IDLI_VADA | Breakfast | 158.1 | 165 | 151.8 | 158 | -6.3 | -7 |
| MASALA_DOSA | Breakfast | 107.1 | 112 | 100.4 | 105 | -6.7 | -7 |
| CHICKEN_BIRYANI | Lunch | 89.9 | 84 | 89.1 | 84 | -0.8 | 0 |
| PANEER_BOWL | Lunch | 87.3 | 82 | 87.4 | 83 | 0.1 | 1 |
| VEG_THALI | Lunch | 162.5 | 169 | 167.5 | 174 | 5.0 | 5 |
| COLD_COFFEE | Snacks | 120.3 | 147 | 109.0 | 130 | -11.3 | -17 |
| FRUIT_SALAD | Snacks | 68.3 | 62 | 61.5 | 56 | -6.8 | -6 |
| SAMOSA_PLATE | Snacks | 127.1 | 141 | 127.3 | 142 | 0.2 | 1 |

## AT-03: Mentor Shortage Penalty Sensitivity (`2026-10-13`)
- **Status**: **PASS**

| shortage_multiplier | mean_critical_fractile | total_recommended_prep_qty | total_expected_waste_units | total_expected_shortage_units | total_expected_waste_cost | total_expected_shortage_cost |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0.3908 | 822 | 71.68 | 139.18 | 2024.82 | 2886.18 |
| 1.0 | 0.5516 | 925 | 120.41 | 84.91 | 3595.15 | 3550.74 |
| 2.0 | 0.7037 | 1024 | 182.39 | 47.89 | 5781.17 | 3975.31 |

- **Trade-off Curve**: `reports/figures/fig6_shortage_penalty_tradeoff.png`
