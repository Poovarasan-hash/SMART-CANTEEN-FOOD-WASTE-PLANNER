"""Safe quantity rules (Newsvendor critical fractile) and food-safety/shelf-life guardrails (FR-03, NFR-01)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from canteen_planner.config import ProjectPaths, load_item_cost_matrix
from canteen_planner.modeling import build_causal_features, predict_demand_with_intervals


def compute_safe_quantity_row(
    pred_p10: float,
    pred_p50: float,
    pred_p90: float,
    item_sigma: float,
    waste_penalty: float,
    shortage_penalty: float,
    shelf_life_slots: int,
    can_carryover: bool,
    min_batch_prep: int,
    max_safe_prep: int,
    shortage_multiplier: float = 1.0,
    waste_multiplier: float = 1.0,
    strict_single_slot_perishability: bool = False,
) -> dict[str, Any]:
    """Compute cost-optimal safe prep quantity under Newsvendor critical fractile and NFR-01 guardrails."""
    eff_shortage = max(0.01, float(shortage_penalty) * float(shortage_multiplier))
    eff_waste = max(0.01, float(waste_penalty) * float(waste_multiplier))

    effective_shelf_life = 1 if strict_single_slot_perishability else int(shelf_life_slots)
    effective_carryover = False if strict_single_slot_perishability else bool(can_carryover)

    # If item cannot carry over (shelf_life_slots == 1), tighten waste exposure if previously multi-slot
    if strict_single_slot_perishability and int(shelf_life_slots) > 1:
        eff_waste = max(eff_waste, eff_waste * 2.5)

    critical_fractile = float(eff_shortage / (eff_shortage + eff_waste))
    critical_fractile = float(np.clip(critical_fractile, 0.05, 0.95))
    z_score = float(norm.ppf(critical_fractile))

    # Effective uncertainty combines empirical validation RMSE/sigma and conformal interval width
    interval_sigma = max(2.0, (float(pred_p90) - float(pred_p10)) / (2.0 * 1.28155))
    sigma_eff = max(float(item_sigma), interval_sigma)

    uncapped_qty = float(pred_p50) + z_score * sigma_eff

    # NFR-01: Food-safety & shelf-life constraints never bypassed
    guardrail_notes: list[str] = []
    safe_ceiling = int(max_safe_prep)

    if effective_shelf_life <= 1 and not effective_carryover:
        # 1-slot perishable ceiling: never exceed configured max_safe_prep OR upper P90 safety cap
        perishability_cap = int(np.ceil(max(float(pred_p90), float(min_batch_prep))))
        if perishability_cap < safe_ceiling:
            safe_ceiling = perishability_cap
            guardrail_notes.append("1-slot perishable P90 ceiling applied")

    clamped = int(np.clip(round(uncapped_qty), int(min_batch_prep), max(int(min_batch_prep), safe_ceiling)))
    guardrail_triggered = clamped != int(round(uncapped_qty))
    if round(uncapped_qty) > int(max_safe_prep):
        guardrail_notes.append(f"Clamped to max_safe_prep={int(max_safe_prep)}")
    elif round(uncapped_qty) < int(min_batch_prep):
        guardrail_notes.append(f"Raised to min_batch_prep={int(min_batch_prep)}")

    # Compute analytical expected waste & lost-sales cost under N(pred_p50, sigma_eff)
    exp_waste_units, exp_shortage_units = expected_waste_and_shortage(
        prep_qty=float(clamped), mean_demand=float(pred_p50), sigma=sigma_eff
    )
    exp_waste_cost = round(exp_waste_units * eff_waste, 2)
    exp_shortage_cost = round(exp_shortage_units * eff_shortage, 2)

    return {
        "effective_waste_penalty": round(eff_waste, 2),
        "effective_shortage_penalty": round(eff_shortage, 2),
        "effective_shelf_life_slots": effective_shelf_life,
        "critical_fractile": round(critical_fractile, 4),
        "safety_z": round(z_score, 3),
        "sigma_eff": round(sigma_eff, 2),
        "uncapped_newsvendor_qty": int(round(uncapped_qty)),
        "recommended_prep_qty": clamped,
        "guardrail_triggered": guardrail_triggered,
        "guardrail_note": "; ".join(guardrail_notes) if guardrail_notes else "Within shelf-life & batch limits",
        "expected_waste_units": round(exp_waste_units, 2),
        "expected_shortage_units": round(exp_shortage_units, 2),
        "expected_waste_cost": exp_waste_cost,
        "expected_shortage_cost": exp_shortage_cost,
        "expected_total_penalty_cost": round(exp_waste_cost + exp_shortage_cost, 2),
    }


def expected_waste_and_shortage(prep_qty: float, mean_demand: float, sigma: float) -> tuple[float, float]:
    """Analytical Newsvendor expected leftover and expected unmet demand under Normal(mean_demand, sigma^2)."""
    s = max(1e-6, float(sigma))
    z = (float(prep_qty) - float(mean_demand)) / s
    pdf = float(norm.pdf(z))
    cdf = float(norm.cdf(z))
    exp_shortage = max(0.0, s * (pdf - z * (1.0 - cdf)))
    exp_waste = max(0.0, (float(prep_qty) - float(mean_demand)) + exp_shortage)
    return exp_waste, exp_shortage


def recommend_prep_quantities(
    predictions_df: pd.DataFrame,
    items_df: pd.DataFrame | None = None,
    shortage_multiplier: float = 1.0,
    waste_multiplier: float = 1.0,
    strict_single_slot_perishability: bool = False,
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """Attach safe prep recommendations, critical fractile, and expected costs to predicted demand rows."""
    p = paths or ProjectPaths.from_root()
    cost_df = items_df if items_df is not None else load_item_cost_matrix(p)

    merged = predictions_df.copy()
    needed_cost_cols = [
        "item_id",
        "item_name",
        "selling_price",
        "unit_cost",
        "waste_penalty_per_unit",
        "shortage_penalty_per_unit",
        "shelf_life_slots",
        "can_carryover",
        "max_safe_prep",
        "min_batch_prep",
        "perishability_tier",
    ]
    missing_cost_cols = [c for c in needed_cost_cols if c not in merged.columns]
    if missing_cost_cols:
        merged = merged.merge(cost_df[["item_id"] + missing_cost_cols], on="item_id", how="left")

    opt_records: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        res = compute_safe_quantity_row(
            pred_p10=float(row["pred_p10"]),
            pred_p50=float(row["pred_p50"]),
            pred_p90=float(row["pred_p90"]),
            item_sigma=float(row.get("item_sigma", 10.0)),
            waste_penalty=float(row["waste_penalty_per_unit"]),
            shortage_penalty=float(row["shortage_penalty_per_unit"]),
            shelf_life_slots=int(row["shelf_life_slots"]),
            can_carryover=bool(row["can_carryover"]),
            min_batch_prep=int(row["min_batch_prep"]),
            max_safe_prep=int(row["max_safe_prep"]),
            shortage_multiplier=shortage_multiplier,
            waste_multiplier=waste_multiplier,
            strict_single_slot_perishability=strict_single_slot_perishability,
        )
        opt_records.append(res)

    opt_df = pd.DataFrame(opt_records, index=merged.index)
    return pd.concat([merged, opt_df], axis=1)


def forecast_upcoming_service(
    ledger_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    artifact: dict[str, Any],
    target_date: str,
    event_flag_override: int | None = None,
    weather_override: str | None = None,
    day_type_override: str | None = None,
    shortage_multiplier: float = 1.0,
    waste_multiplier: float = 1.0,
    strict_single_slot_perishability: bool = False,
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """Build leak-free features for a target planning date and return full item-level prep recommendations."""
    p = paths or ProjectPaths.from_root()
    items_df = load_item_cost_matrix(p)

    # Check calendar entry or construct default
    cal_match = calendar_df.loc[calendar_df["service_date"] == target_date]
    if not cal_match.empty:
        cal_row = cal_match.iloc[0]
        event_flag = int(cal_row["event_flag"])
        day_type = str(cal_row["day_type"])
        weather = str(cal_row["weather_condition"])
        event_name = str(cal_row.get("event_name", "None"))
    else:
        dt = pd.to_datetime(target_date)
        is_wknd = dt.weekday() >= 5
        event_flag = 0
        day_type = "Weekend" if is_wknd else "Weekday"
        weather = "Clear"
        event_name = "None"

    if event_flag_override is not None:
        event_flag = int(event_flag_override)
        if event_flag == 0 and day_type == "EventDay":
            dt = pd.to_datetime(target_date)
            day_type = "Weekend" if dt.weekday() >= 5 else "Weekday"
            event_name = "Cancelled Event"
        elif event_flag == 1 and day_type != "EventDay":
            day_type = "EventDay"
            event_name = "Scheduled Event"
    if day_type_override is not None:
        day_type = day_type_override
    if weather_override is not None:
        weather = weather_override

    # Use strictly historical ledger rows strictly BEFORE target_date to compute causal rolling lags
    hist_df = ledger_df.loc[ledger_df["service_date"] < target_date].copy()
    if hist_df.empty:
        hist_df = ledger_df.copy()

    placeholder_rows: list[dict[str, Any]] = []
    for _, item in items_df.iterrows():
        placeholder_rows.append(
            {
                "service_date": target_date,
                "meal_slot": item["meal_slot"],
                "item_id": item["item_id"],
                "units_prepared": 0,
                "units_sold": 0,
                "leftover_units": 0,
                "documented_disposal_units": 0,
                "disposal_note": "",
                "price_band": item["price_band"],
                "event_flag": event_flag,
                "day_type": day_type,
                "weather_condition": weather,
                "sellout_progress_pct": 1.0,
                "notes": f"Forecast horizon ({event_name})",
                "accounted_units": 0,
                "reconciliation_diff": 0,
                "has_documented_disposal": False,
                "fr01_strict_eq_ok": True,
                "reconciliation_status": "FORECAST_HORIZON",
                "is_closed_day": False,
                "is_censored": False,
                "item_name": item["item_name"],
                "selling_price": item["selling_price"],
                "unit_cost": item["unit_cost"],
                "waste_penalty_per_unit": item["waste_penalty_per_unit"],
                "shortage_penalty_per_unit": item["shortage_penalty_per_unit"],
                "shelf_life_slots": item["shelf_life_slots"],
                "can_carryover": item["can_carryover"],
                "max_safe_prep": item["max_safe_prep"],
                "min_batch_prep": item["min_batch_prep"],
                "perishability_tier": item["perishability_tier"],
                "estimated_unconstrained_demand": np.nan,
                "spot_estimated_total_demand": np.nan,
            }
        )

    combined = pd.concat([hist_df, pd.DataFrame(placeholder_rows)], ignore_index=True)
    feat_all = build_causal_features(combined)
    target_feats = feat_all.loc[feat_all["service_date"] == target_date].copy()
    target_feats["event_name"] = event_name

    preds = predict_demand_with_intervals(artifact, target_feats)
    planned = recommend_prep_quantities(
        preds,
        items_df=items_df,
        shortage_multiplier=shortage_multiplier,
        waste_multiplier=waste_multiplier,
        strict_single_slot_perishability=strict_single_slot_perishability,
        paths=p,
    )
    return planned.reset_index(drop=True)
