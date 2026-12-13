"""Inventory reconciliation (FR-01), schema cleaning (T2), censoring flags, and closure handling (NFR-03)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from canteen_planner.config import ProjectPaths, load_item_cost_matrix, load_team_config


REQUIRED_RAW_COLUMNS = [
    "service_date",
    "meal_slot",
    "item_id",
    "units_prepared",
    "units_sold",
    "leftover_units",
    "price_band",
    "event_flag",
    "day_type",
]


def reconcile_inventory_ledger(
    paths: ProjectPaths | None = None,
    apply_closures: bool = True,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw records, verify FR-01 balance, detect stock-out censoring, and apply NFR-03 closures.

    Raw files under ``data/raw/`` are never modified.
    """
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()

    raw_df = pd.read_csv(p.raw_daily_log)
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Raw dataset missing required SRS columns: {missing_cols}")

    items_df = load_item_cost_matrix(p)
    team_cfg = load_team_config(p)
    spot_df = pd.read_csv(p.spot_counts_2days) if p.spot_counts_2days.exists() else pd.DataFrame()
    closures_df = (
        pd.read_csv(p.closure_overrides)
        if apply_closures and p.closure_overrides.exists()
        else pd.DataFrame(columns=["service_date", "is_closed", "reason"])
    )

    df = raw_df.copy()
    cleaning_events: list[dict[str, Any]] = []

    # 1. Schema normalization: dates, strings, numeric types
    orig_dates = df["service_date"].astype(str)
    parsed_dates = pd.to_datetime(orig_dates, format="mixed").dt.strftime("%Y-%m-%d")
    date_fixed_count = int((orig_dates != parsed_dates).sum())
    df["service_date"] = parsed_dates
    if date_fixed_count > 0:
        cleaning_events.append(
            {"step": "date_format_normalization", "rows_affected": date_fixed_count, "rule": "Standardized to YYYY-MM-DD"}
        )

    day_type_map = {
        "weekday": "Weekday",
        "examday": "ExamDay",
        "eventday": "EventDay",
        "weekend": "Weekend",
        "closure": "Closure",
    }
    for col in ("meal_slot", "price_band", "day_type", "item_id"):
        raw_vals = df[col].astype(str)
        if col == "item_id":
            cleaned = raw_vals.str.strip().str.upper()
        elif col == "day_type":
            stripped = raw_vals.str.strip()
            cleaned = stripped.str.lower().map(day_type_map).fillna(stripped)
        else:
            cleaned = raw_vals.str.strip().str.title()
        changed = int((raw_vals != cleaned).sum())
        df[col] = cleaned
        if changed > 0:
            cleaning_events.append(
                {"step": f"normalize_{col}", "rows_affected": changed, "rule": "Trim whitespace & canonical case"}
            )

    if "documented_disposal_units" not in df.columns:
        df["documented_disposal_units"] = 0
    if "disposal_note" not in df.columns:
        df["disposal_note"] = ""
    if "weather_condition" not in df.columns:
        df["weather_condition"] = "Clear"
    if "sellout_progress_pct" not in df.columns:
        df["sellout_progress_pct"] = 1.0
    if "notes" not in df.columns:
        df["notes"] = ""

    # Track missingness before imputation
    missing_counts_before = {col: int(df[col].isna().sum()) for col in REQUIRED_RAW_COLUMNS if df[col].isna().any()}

    # 2. Numeric coercion & safe missingness handling for leftover_units
    for num_col in ("units_prepared", "units_sold", "leftover_units", "documented_disposal_units", "event_flag"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    missing_leftover_mask = df["leftover_units"].isna() & df["units_prepared"].notna() & df["units_sold"].notna()
    imputed_leftover_count = int(missing_leftover_mask.sum())
    if imputed_leftover_count > 0:
        df.loc[missing_leftover_mask, "leftover_units"] = (
            df.loc[missing_leftover_mask, "units_prepared"]
            - df.loc[missing_leftover_mask, "units_sold"]
            - df.loc[missing_leftover_mask, "documented_disposal_units"].fillna(0)
        ).clip(lower=0)
        df.loc[missing_leftover_mask, "notes"] = (
            df.loc[missing_leftover_mask, "notes"].fillna("") + " | Imputed missing leftover from balance"
        ).str.strip(" |")
        cleaning_events.append(
            {
                "step": "impute_missing_leftover",
                "rows_affected": imputed_leftover_count,
                "rule": "leftover = max(0, prepared - sold - documented_disposal)",
            }
        )

    df["documented_disposal_units"] = df["documented_disposal_units"].fillna(0).astype(int)
    df["units_prepared"] = df["units_prepared"].fillna(0).astype(int)
    df["units_sold"] = df["units_sold"].fillna(0).astype(int)
    df["leftover_units"] = df["leftover_units"].fillna(0).astype(int)
    df["event_flag"] = df["event_flag"].fillna(0).astype(int)

    # 3. FR-01: Inventory reconciliation check:
    # When no other disposal is documented (documented_disposal_units == 0), check prepared == sold + leftover.
    # More generally, expected_prepared = sold + leftover + documented_disposal_units.
    df["accounted_units"] = df["units_sold"] + df["leftover_units"] + df["documented_disposal_units"]
    df["reconciliation_diff"] = df["units_prepared"] - df["accounted_units"]
    df["has_documented_disposal"] = df["documented_disposal_units"] > 0
    df["fr01_strict_eq_ok"] = np.where(
        ~df["has_documented_disposal"],
        df["units_prepared"] == (df["units_sold"] + df["leftover_units"]),
        df["reconciliation_diff"] == 0,
    )
    df["reconciliation_status"] = np.where(
        df["reconciliation_diff"] != 0,
        "MISMATCH_FLAGGED",
        np.where(df["has_documented_disposal"], "RECONCILED_WITH_DISPOSAL", "RECONCILED_EXACT"),
    )

    # 4. NFR-03: Manual correction of unusual closure days
    closed_dates: set[str] = set()
    if not closures_df.empty:
        closures_df["service_date"] = pd.to_datetime(closures_df["service_date"], format="mixed").dt.strftime("%Y-%m-%d")
        closures_df["is_closed"] = closures_df["is_closed"].astype(str).str.lower().isin(["true", "1", "yes"])
        closed_dates = set(closures_df.loc[closures_df["is_closed"], "service_date"].tolist())

    df["is_closed_day"] = df["service_date"].isin(closed_dates)
    if int(df["is_closed_day"].sum()) > 0:
        df.loc[df["is_closed_day"], "day_type"] = "Closure"
        cleaning_events.append(
            {
                "step": "apply_manual_closure_overrides_nfr03",
                "rows_affected": int(df["is_closed_day"].sum()),
                "closed_dates": sorted(list(closed_dates)),
            }
        )

    # 5. FR-03 / AT-01: Stock-out censoring detection (observed sales <= true demand when stock hits 0)
    # Exclude closed days where prepared == 0 because closure caused zero service, not a demand stock-out.
    df["is_censored"] = (~df["is_closed_day"]) & (df["units_prepared"] > 0) & (df["leftover_units"] == 0) & (
        df["units_sold"] >= df["units_prepared"]
    )

    # Calibrate censoring uplift from 2-day observed spot counts (SRS Section 05)
    default_uplift = float(team_cfg.get("spot_count_censoring_uplift", {}).get("default_censored_uplift_factor", 1.18))
    if not spot_df.empty and {"observed_sold", "spot_estimated_total_demand"}.issubset(spot_df.columns):
        spot_ratios = (
            spot_df["spot_estimated_total_demand"].astype(float)
            / spot_df["observed_sold"].clip(lower=1).astype(float)
        )
        calibrated_uplift = float(np.clip(spot_ratios.mean(), 1.05, 1.45))
    else:
        calibrated_uplift = default_uplift

    # Merge item metadata (unit_cost, penalties, shelf_life_slots, max_safe_prep, etc.)
    meta_cols = [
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
    df = df.merge(items_df[meta_cols], on="item_id", how="left")

    # Compute censoring-aware estimated unconstrained demand (strictly separate from observed units_sold!)
    # If spot-count timing (sellout_progress_pct < 0.95) is known, blend time-expansion & spot-calibrated uplift.
    progress = pd.to_numeric(df["sellout_progress_pct"], errors="coerce").fillna(1.0).clip(lower=0.50, upper=1.0)
    time_implied_uplift = np.where(progress < 0.98, np.minimum(1.0 / progress, 1.40), calibrated_uplift)
    censored_factor = 0.5 * calibrated_uplift + 0.5 * time_implied_uplift

    df["estimated_unconstrained_demand"] = np.where(
        df["is_censored"],
        np.ceil(df["units_sold"] * censored_factor).astype(int),
        df["units_sold"],
    )

    # Attach exact spot-count observation where directly observed
    if not spot_df.empty:
        spot_lookup = spot_df[["service_date", "meal_slot", "item_id", "spot_estimated_total_demand"]].copy()
        spot_lookup["service_date"] = pd.to_datetime(spot_lookup["service_date"], format="mixed").dt.strftime("%Y-%m-%d")
        df = df.merge(spot_lookup, on=["service_date", "meal_slot", "item_id"], how="left")
        has_spot = df["spot_estimated_total_demand"].notna()
        df.loc[has_spot, "estimated_unconstrained_demand"] = df.loc[has_spot, "spot_estimated_total_demand"].astype(int)
    else:
        df["spot_estimated_total_demand"] = np.nan

    # Sort chronologically to enforce time ordering (T3 validity)
    slot_order = {"Breakfast": 0, "Lunch": 1, "Snacks": 2}
    df["_slot_rank"] = df["meal_slot"].map(slot_order).fillna(9)
    df = df.sort_values(["service_date", "_slot_rank", "item_id"]).drop(columns=["_slot_rank"]).reset_index(drop=True)

    summary = {
        "total_rows": int(len(df)),
        "reconciled_exact_count": int((df["reconciliation_status"] == "RECONCILED_EXACT").sum()),
        "reconciled_with_disposal_count": int((df["reconciliation_status"] == "RECONCILED_WITH_DISPOSAL").sum()),
        "mismatch_flagged_count": int((df["reconciliation_status"] == "MISMATCH_FLAGGED").sum()),
        "censored_service_count": int(df["is_censored"].sum()),
        "censored_rate_pct": round(100.0 * float(df["is_censored"].mean()), 2),
        "closed_day_rows": int(df["is_closed_day"].sum()),
        "closed_dates": sorted(list(closed_dates)),
        "spot_calibrated_uplift_factor": round(calibrated_uplift, 4),
        "missing_counts_before_cleaning": missing_counts_before,
        "cleaning_events": cleaning_events,
    }

    if save_outputs:
        df.to_csv(p.reconciled_ledger, index=False)
        with p.cleaning_log.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return df, summary
