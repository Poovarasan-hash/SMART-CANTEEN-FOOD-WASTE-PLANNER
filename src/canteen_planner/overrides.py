"""Manager override persistence (FR-05) and manual closure correction (NFR-03)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from canteen_planner.config import ProjectPaths
from canteen_planner.optimizer import expected_waste_and_shortage


OVERRIDE_COLUMNS = [
    "service_date",
    "meal_slot",
    "item_id",
    "model_recommended_qty",
    "manager_override_qty",
    "reason",
    "updated_by",
    "updated_at",
]

CLOSURE_COLUMNS = [
    "service_date",
    "is_closed",
    "reason",
    "corrected_by",
    "corrected_at",
]


def load_manager_overrides(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load persisted manager overrides."""
    p = paths or ProjectPaths.from_root()
    if not p.manager_overrides.exists():
        return pd.DataFrame(columns=OVERRIDE_COLUMNS)
    df = pd.read_csv(p.manager_overrides)
    if df.empty:
        return pd.DataFrame(columns=OVERRIDE_COLUMNS)
    df["service_date"] = pd.to_datetime(df["service_date"], format="mixed").dt.strftime("%Y-%m-%d")
    return df


def save_manager_override(
    service_date: str,
    meal_slot: str,
    item_id: str,
    model_recommended_qty: int,
    manager_override_qty: int,
    reason: str,
    updated_by: str = "Canteen Manager",
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """Insert or update a manager quantity override (FR-05)."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()
    df = load_manager_overrides(p)
    norm_date = pd.to_datetime(service_date).strftime("%Y-%m-%d")
    norm_slot = meal_slot.strip().title()
    norm_item = item_id.strip().upper()

    mask = (df["service_date"] == norm_date) & (df["meal_slot"] == norm_slot) & (df["item_id"] == norm_item)
    df = df.loc[~mask].copy()

    new_row = pd.DataFrame(
        [
            {
                "service_date": norm_date,
                "meal_slot": norm_slot,
                "item_id": norm_item,
                "model_recommended_qty": int(model_recommended_qty),
                "manager_override_qty": int(max(0, manager_override_qty)),
                "reason": reason.strip() or "Manager operational judgment",
                "updated_by": updated_by,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        ]
    )
    out = pd.concat([df, new_row], ignore_index=True)
    out.to_csv(p.manager_overrides, index=False)
    return out


def apply_manager_overrides(plan_df: pd.DataFrame, overrides_df: pd.DataFrame) -> pd.DataFrame:
    """Merge manager overrides onto forecast plan and recompute NFR-01 guardrails and expected cost."""
    work = plan_df.copy()
    if overrides_df.empty:
        work["manager_override_qty"] = pd.NA
        work["reason"] = ""
    else:
        latest = overrides_df.drop_duplicates(subset=["service_date", "meal_slot", "item_id"], keep="last")
        work = work.merge(
            latest[["service_date", "meal_slot", "item_id", "manager_override_qty", "reason"]],
            on=["service_date", "meal_slot", "item_id"],
            how="left",
        )

    override_numeric = pd.to_numeric(work["manager_override_qty"], errors="coerce")
    work["is_overridden"] = override_numeric.notna()
    work["final_prep_qty"] = override_numeric.fillna(work["recommended_prep_qty"]).astype(int)
    work["override_reason"] = work["reason"].fillna("")
    work = work.drop(columns=["reason"])

    warnings_list: list[str] = []
    final_waste_costs: list[float] = []
    final_shortage_costs: list[float] = []

    for _, row in work.iterrows():
        qty = int(row["final_prep_qty"])
        max_cap = int(row["max_safe_prep"])
        min_cap = int(row["min_batch_prep"])
        if qty > max_cap:
            warnings_list.append(f"ALERT (NFR-01): Override {qty} exceeds safe cap {max_cap}")
        elif 0 < qty < min_cap:
            warnings_list.append(f"Below min batch {min_cap}")
        else:
            warnings_list.append("OK")

        ew, es = expected_waste_and_shortage(
            prep_qty=float(qty),
            mean_demand=float(row["pred_p50"]),
            sigma=float(row["sigma_eff"]),
        )
        final_waste_costs.append(round(ew * float(row["effective_waste_penalty"]), 2))
        final_shortage_costs.append(round(es * float(row["effective_shortage_penalty"]), 2))

    work["override_safety_warning"] = warnings_list
    work["final_expected_waste_cost"] = final_waste_costs
    work["final_expected_shortage_cost"] = final_shortage_costs
    work["final_expected_total_cost"] = (
        work["final_expected_waste_cost"] + work["final_expected_shortage_cost"]
    ).round(2)
    return work


def load_closure_overrides(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load NFR-03 closure override records."""
    p = paths or ProjectPaths.from_root()
    if not p.closure_overrides.exists():
        return pd.DataFrame(columns=CLOSURE_COLUMNS)
    df = pd.read_csv(p.closure_overrides)
    if df.empty:
        return pd.DataFrame(columns=CLOSURE_COLUMNS)
    df["service_date"] = pd.to_datetime(df["service_date"], format="mixed").dt.strftime("%Y-%m-%d")
    return df


def save_closure_override(
    service_date: str,
    is_closed: bool,
    reason: str,
    corrected_by: str = "Canteen Manager",
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """Manually mark or unmark an unusual closure day (NFR-03)."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()
    df = load_closure_overrides(p)
    norm_date = pd.to_datetime(service_date).strftime("%Y-%m-%d")
    df = df.loc[df["service_date"] != norm_date].copy()
    new_row = pd.DataFrame(
        [
            {
                "service_date": norm_date,
                "is_closed": bool(is_closed),
                "reason": reason.strip() or "Manual closure correction",
                "corrected_by": corrected_by,
                "corrected_at": datetime.now().isoformat(timespec="seconds"),
            }
        ]
    )
    out = pd.concat([df, new_row], ignore_index=True).sort_values("service_date").reset_index(drop=True)
    out.to_csv(p.closure_overrides, index=False)
    return out
