"""Service layer adapting forecasting, cost simulation, and audit outputs for the web UI."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from canteen_planner.acceptance import run_all_acceptance_tests  # noqa: E402
from canteen_planner.cli import run_full_pipeline  # noqa: E402
from canteen_planner.config import ProjectPaths, load_item_cost_matrix, load_team_config  # noqa: E402
from canteen_planner.modeling import (  # noqa: E402
    build_causal_features,
    load_model_artifact,
    predict_demand_with_intervals,
)
from canteen_planner.optimizer import forecast_upcoming_service  # noqa: E402
from canteen_planner.overrides import (  # noqa: E402
    apply_manager_overrides,
    load_closure_overrides,
    load_manager_overrides,
    save_closure_override,
    save_manager_override,
)
from canteen_planner.reconciliation import reconcile_inventory_ledger  # noqa: E402
from canteen_planner.simulator import simulate_three_policies  # noqa: E402


POLICY_DISPLAY_MAP = {
    "1. Rolling Baseline Mean": "1. Historical Rolling Average",
    "2. Low-Waste Conservative (P25)": "2. Conservative Low-Waste Plan",
    "3. Cost-Optimal Censoring-Aware ML": "3. Smart Cost-Balanced Plan",
    "0. Historical Actual Practice (Ref)": "0. Past Kitchen Practice (Ref)",
}

METHOD_DISPLAY_MAP = {
    "RandomForest_CensoringAware": "Adaptive Multi-Factor Planner",
    "GBR_CensoringAware": "Gradient Trend Planner",
    "Ridge_CensoringAware": "Linear Trend Planner",
    "SeasonalRollingBaseline": "Seasonal Rolling Average",
    "Naive_ObservedSales_GBR": "Uncorrected Sales Average",
}


@dataclass
class AppContext:
    """Loaded configuration, data tables, and saved forecast engine state."""

    paths: ProjectPaths
    team_cfg: dict[str, Any]
    items_df: pd.DataFrame
    ledger_df: pd.DataFrame
    calendar_df: pd.DataFrame
    artifact: dict[str, Any]
    currency: str


def ensure_app_ready(paths: ProjectPaths) -> None:
    """Ensure initial ledger, forecast engine state, and report outputs exist."""
    if (
        not paths.reconciled_ledger.exists()
        or not paths.model_artifact.exists()
        or not (paths.reports_dir / "results_table.csv").exists()
    ):
        run_full_pipeline(paths=paths)


def load_app_context(paths: ProjectPaths | None = None) -> AppContext:
    """Load all datasets and configuration required by the web views."""
    p = paths or ProjectPaths.from_root()
    ensure_app_ready(p)
    team_cfg = load_team_config(p)
    items_df = load_item_cost_matrix(p)
    ledger_df = pd.read_csv(p.reconciled_ledger)
    calendar_df = pd.read_csv(p.event_calendar)
    try:
        artifact = load_model_artifact(p)
    except Exception:
        run_full_pipeline(paths=p)
        ledger_df = pd.read_csv(p.reconciled_ledger)
        artifact = load_model_artifact(p)
    return AppContext(
        paths=p,
        team_cfg=team_cfg,
        items_df=items_df,
        ledger_df=ledger_df,
        calendar_df=calendar_df,
        artifact=artifact,
        currency=str(team_cfg.get("currency_symbol", "INR")),
    )


def get_daily_prep_plan(
    ctx: AppContext,
    target_date: str,
    event_override: int | None,
    weather_override: str | None,
    shortage_mult: float,
    waste_mult: float,
    strict_perishability: bool,
) -> pd.DataFrame:
    """Generate the next-service prep plan merged with manager overrides."""
    plan_df = forecast_upcoming_service(
        ledger_df=ctx.ledger_df,
        calendar_df=ctx.calendar_df,
        artifact=ctx.artifact,
        target_date=target_date,
        event_flag_override=event_override,
        weather_override=weather_override,
        shortage_multiplier=shortage_mult,
        waste_multiplier=waste_mult,
        strict_single_slot_perishability=strict_perishability,
        paths=ctx.paths,
    )
    overrides_df = load_manager_overrides(ctx.paths)
    return apply_manager_overrides(plan_df, overrides_df)


def get_policy_simulation(
    ctx: AppContext,
    shortage_mult: float,
    waste_mult: float,
    strict_perishability: bool,
) -> dict[str, Any]:
    """Run the 3-policy cost simulation with manager-friendly display labels."""
    feat_df = build_causal_features(ctx.ledger_df)
    holdout_dates = set(ctx.artifact["split_dates"]["holdout"])
    holdout_rows = feat_df.loc[feat_df["service_date"].isin(holdout_dates) & (~feat_df["is_closed_day"])]
    holdout_preds = predict_demand_with_intervals(ctx.artifact, holdout_rows)

    sim_res = simulate_three_policies(
        holdout_preds,
        shortage_multiplier=shortage_mult,
        waste_multiplier=waste_mult,
        strict_single_slot_perishability=strict_perishability,
        paths=ctx.paths,
        save_outputs=False,
    )
    summary_df = sim_res["summary_df"].copy()
    summary_df["policy"] = summary_df["policy"].map(lambda x: POLICY_DISPLAY_MAP.get(x, x))
    sim_res["summary_df"] = summary_df
    return sim_res


def get_accuracy_tables(ctx: AppContext) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load forecast comparison and per-item accuracy tables with clean business labels."""
    results_df = pd.read_csv(ctx.paths.reports_dir / "results_table.csv")
    results_df["Forecasting Method"] = results_df["model_name"].map(lambda x: METHOD_DISPLAY_MAP.get(x, x))
    results_df["Accounts for Sell-Outs"] = results_df["censoring_aware"].map({True: "Yes", False: "No"})
    display_results = results_df[
        [
            "Forecasting Method",
            "Accounts for Sell-Outs",
            "val_MAE",
            "holdout_MAE",
            "holdout_RMSE",
            "holdout_WAPE_pct",
            "holdout_Bias",
        ]
    ].rename(
        columns={
            "val_MAE": "Validation MAE",
            "holdout_MAE": "Holdout MAE",
            "holdout_RMSE": "Holdout RMSE",
            "holdout_WAPE_pct": "Error Rate (%)",
            "holdout_Bias": "Average Bias",
        }
    )

    by_item_path = ctx.paths.reports_dir / "holdout_errors_by_item.csv"
    by_item_df = None
    if by_item_path.exists():
        raw_items = pd.read_csv(by_item_path)
        by_item_df = raw_items.rename(
            columns={
                "item_id": "Item ID",
                "item_name": "Menu Item",
                "meal_slot": "Meal Slot",
                "holdout_services": "Days Checked",
                "actual_mean": "Avg Demand",
                "baseline_MAE": "Rolling Avg MAE",
                "model_MAE": "Planner MAE",
                "interval_coverage_pct": "Range Coverage (%)",
            }
        )
    return display_results, by_item_df


def get_scenario_checks(ctx: AppContext) -> list[dict[str, Any]]:
    """Load operational scenario checks formatted in plain canteen language."""
    log_path = ctx.paths.reports_dir / "acceptance_test_logs.json"
    if log_path.exists():
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        payload = run_all_acceptance_tests(
            ctx.ledger_df, ctx.calendar_df, ctx.artifact, paths=ctx.paths, save_outputs=True
        )

    formatted: list[dict[str, Any]] = []
    for res in payload["results"]:
        tid = res["test_id"]
        if tid == "AT-01":
            m = res["metrics"]
            formatted.append(
                {
                    "title": "Check 1 — Early Sell-Out Adjustment",
                    "status": "PASS" if res["passed"] else "FAIL",
                    "summary": "Ensures popular dishes that sell out early are not underestimated as full demand.",
                    "details": {
                        "Popular Items Checked": ", ".join(m["bestseller_items"]),
                        "Early Sell-Out Services": m["censored_bestseller_rows"],
                        "Average Units Sold": m["mean_observed_sold"],
                        "Estimated Unconstrained Demand": m["mean_est_unconstrained"],
                        "Uncorrected Sales Estimate": m["mean_naive_observed_pred"],
                        "Sell-Out-Aware Forecast": m["mean_censoring_aware_pred_p50"],
                    },
                }
            )
        elif tid == "AT-02":
            m = res["metrics"]
            formatted.append(
                {
                    "title": f"Check 2 — Cancelled Event Response ({res['target_date']})",
                    "status": "PASS" if res["passed"] else "FAIL",
                    "summary": "Confirms prep quantities drop automatically when a planned campus event is cancelled.",
                    "details": {
                        "Prep Qty with Event Active": f"{m['total_prep_qty_with_event']} units",
                        "Prep Qty After Cancellation": f"{m['total_prep_qty_cancelled']} units",
                        "Net Reduction": f"{m['net_prep_reduction_units']} units",
                    },
                }
            )
        else:
            sw = res["sweep_summary"]
            formatted.append(
                {
                    "title": f"Check 3 — Shortage Penalty Trade-Off ({res['target_date']})",
                    "status": "PASS" if res["passed"] else "FAIL",
                    "summary": "Verifies prep recommendations rise smoothly when shortage penalties increase.",
                    "table": pd.DataFrame(sw).rename(
                        columns={
                            "shortage_multiplier": "Shortage Weight",
                            "mean_critical_fractile": "Target Service Level",
                            "total_recommended_prep_qty": "Total Prep Qty",
                            "total_expected_waste_units": "Expected Waste (Units)",
                            "total_expected_shortage_units": "Expected Shortage (Units)",
                            "total_expected_waste_cost": "Expected Waste Cost",
                            "total_expected_shortage_cost": "Expected Shortage Cost",
                        }
                    ),
                }
            )
    return formatted


def get_reconciliation_summary(ctx: AppContext) -> dict[str, Any]:
    """Load inventory reconciliation audit summary."""
    if ctx.paths.cleaning_log.exists():
        return json.loads(ctx.paths.cleaning_log.read_text(encoding="utf-8"))
    _, rec_summary = reconcile_inventory_ledger(paths=ctx.paths, apply_closures=True, save_outputs=False)
    return rec_summary


def refresh_full_plan(paths: ProjectPaths) -> None:
    """Re-run ledger reconciliation, forecasting, and scenario checks."""
    run_full_pipeline(paths=paths)


def persist_manager_override(
    paths: ProjectPaths,
    service_date: str,
    meal_slot: str,
    item_id: str,
    suggested_qty: int,
    override_qty: int,
    reason: str,
) -> None:
    """Save a manager prep override."""
    save_manager_override(
        service_date=service_date,
        meal_slot=meal_slot,
        item_id=item_id,
        model_recommended_qty=suggested_qty,
        manager_override_qty=override_qty,
        reason=reason,
        paths=paths,
    )


def persist_closure_and_reconcile(
    paths: ProjectPaths,
    service_date: str,
    is_closed: bool,
    reason: str,
) -> None:
    """Save a manual closure correction and re-reconcile the ledger."""
    save_closure_override(service_date=service_date, is_closed=is_closed, reason=reason, paths=paths)
    reconcile_inventory_ledger(paths=paths, apply_closures=True, save_outputs=True)


def get_closure_table(paths: ProjectPaths) -> pd.DataFrame:
    """Return all recorded closure overrides."""
    return load_closure_overrides(paths)
