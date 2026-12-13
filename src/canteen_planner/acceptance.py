"""Acceptance test verification (AT-01, AT-02, AT-03) and evidence logging (Section 10)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from canteen_planner.config import ProjectPaths, df_to_markdown, load_item_cost_matrix
from canteen_planner.modeling import build_causal_features, predict_demand_with_intervals
from canteen_planner.optimizer import forecast_upcoming_service
from canteen_planner.simulator import simulate_three_policies


def run_at01_censoring_check(ledger_df: pd.DataFrame, artifact: dict[str, Any]) -> dict[str, Any]:
    """AT-01: Verify best-selling item sell-outs are flagged and censoring-aware predictions > naive observed-sales."""
    feat_df = build_causal_features(ledger_df)
    censored_df = feat_df.loc[feat_df["is_censored"]].copy()
    if censored_df.empty:
        raise AssertionError("AT-01 requires censored observations in the ledger.")

    preds = predict_demand_with_intervals(artifact, censored_df)

    # Focus on best-selling items (highest total observed sales)
    top_items = (
        ledger_df.groupby("item_id")["units_sold"].sum().sort_values(ascending=False).head(3).index.tolist()
    )
    bestsellers = preds.loc[preds["item_id"].isin(top_items)].copy()

    # Check 1: Observed sales column stays strictly <= units_prepared (not fabricated)
    observed_untouched = bool((bestsellers["units_sold"] <= bestsellers["units_prepared"]).all())
    # Check 2: Estimated unconstrained demand exceeds observed sales on censored rows
    unconstrained_gt_sold = bool((bestsellers["estimated_unconstrained_demand"] > bestsellers["units_sold"]).all())
    # Check 3: Censoring-aware model mean prediction exceeds naive observed-sales model mean prediction
    mean_censoring_aware = float(bestsellers["pred_p50"].mean())
    mean_naive_observed = float(bestsellers["naive_observed_pred"].mean())
    model_exceeds_naive = mean_censoring_aware > mean_naive_observed

    passed = observed_untouched and unconstrained_gt_sold and model_exceeds_naive
    sample_rows = bestsellers[
        [
            "service_date",
            "item_id",
            "units_prepared",
            "units_sold",
            "sellout_progress_pct",
            "estimated_unconstrained_demand",
            "naive_observed_pred",
            "pred_p50",
        ]
    ].head(6)

    return {
        "test_id": "AT-01",
        "condition": "A best-selling item sells out early",
        "expected_evidence": "Model cannot assume observed sales equal unconstrained demand.",
        "passed": passed,
        "checks": {
            "observed_sales_not_fabricated": observed_untouched,
            "unconstrained_demand_gt_observed_sales": unconstrained_gt_sold,
            "censoring_aware_pred_gt_naive_observed": model_exceeds_naive,
        },
        "metrics": {
            "bestseller_items": top_items,
            "censored_bestseller_rows": int(len(bestsellers)),
            "mean_observed_sold": round(float(bestsellers["units_sold"].mean()), 2),
            "mean_est_unconstrained": round(float(bestsellers["estimated_unconstrained_demand"].mean()), 2),
            "mean_naive_observed_pred": round(mean_naive_observed, 2),
            "mean_censoring_aware_pred_p50": round(mean_censoring_aware, 2),
        },
        "sample_rows": sample_rows.to_dict(orient="records"),
    }


def run_at02_event_cancellation(
    ledger_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    artifact: dict[str, Any],
    paths: ProjectPaths | None = None,
) -> dict[str, Any]:
    """AT-02: Verify prep advice drops responsively when a planned event is cancelled."""
    p = paths or ProjectPaths.from_root()
    planned_events = calendar_df.loc[calendar_df["event_flag"] == 1]
    # Prefer future planned event in horizon, fallback to latest event date
    future_events = planned_events.loc[planned_events["service_date"] > ledger_df["service_date"].max()]
    target_date = (
        str(future_events.iloc[0]["service_date"])
        if not future_events.empty
        else str(planned_events.iloc[-1]["service_date"])
    )

    with_event = forecast_upcoming_service(
        ledger_df, calendar_df, artifact, target_date=target_date, event_flag_override=1, paths=p
    )
    cancelled_event = forecast_upcoming_service(
        ledger_df, calendar_df, artifact, target_date=target_date, event_flag_override=0, paths=p
    )

    comp = with_event[["item_id", "meal_slot", "pred_p50", "recommended_prep_qty"]].merge(
        cancelled_event[["item_id", "pred_p50", "recommended_prep_qty"]],
        on="item_id",
        suffixes=("_event", "_cancelled"),
    )
    comp["forecast_delta"] = (comp["pred_p50_cancelled"] - comp["pred_p50_event"]).round(1)
    comp["prep_qty_delta"] = comp["recommended_prep_qty_cancelled"] - comp["recommended_prep_qty_event"]

    total_event_qty = int(comp["recommended_prep_qty_event"].sum())
    total_cancelled_qty = int(comp["recommended_prep_qty_cancelled"].sum())
    total_event_pred = float(comp["pred_p50_event"].sum())
    total_cancelled_pred = float(comp["pred_p50_cancelled"].sum())

    passed = (total_cancelled_qty < total_event_qty) and (total_cancelled_pred < total_event_pred)

    return {
        "test_id": "AT-02",
        "condition": "One planned event is cancelled",
        "expected_evidence": "New prep advice responds to the changed event feature.",
        "passed": passed,
        "target_date": target_date,
        "metrics": {
            "total_pred_with_event": round(total_event_pred, 1),
            "total_pred_cancelled": round(total_cancelled_pred, 1),
            "total_prep_qty_with_event": total_event_qty,
            "total_prep_qty_cancelled": total_cancelled_qty,
            "net_prep_reduction_units": total_event_qty - total_cancelled_qty,
        },
        "per_item_comparison": comp.to_dict(orient="records"),
    }


def run_at03_shortage_penalty_sensitivity(
    ledger_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    artifact: dict[str, Any],
    holdout_df: pd.DataFrame | None = None,
    paths: ProjectPaths | None = None,
) -> dict[str, Any]:
    """AT-03: Verify changing shortage penalty shifts recommended prep quantity and expected cost trade-off."""
    p = paths or ProjectPaths.from_root()
    next_date = str(calendar_df.loc[calendar_df["service_date"] > ledger_df["service_date"].max()].iloc[0]["service_date"])

    multipliers = [0.5, 1.0, 2.0]
    sweep_rows: list[dict[str, Any]] = []
    item_matrix_rows: list[dict[str, Any]] = []

    for mult in multipliers:
        plan = forecast_upcoming_service(
            ledger_df,
            calendar_df,
            artifact,
            target_date=next_date,
            shortage_multiplier=mult,
            paths=p,
        )
        sweep_rows.append(
            {
                "shortage_multiplier": mult,
                "mean_critical_fractile": round(float(plan["critical_fractile"].mean()), 4),
                "total_recommended_prep_qty": int(plan["recommended_prep_qty"].sum()),
                "total_expected_waste_units": round(float(plan["expected_waste_units"].sum()), 2),
                "total_expected_shortage_units": round(float(plan["expected_shortage_units"].sum()), 2),
                "total_expected_waste_cost": round(float(plan["expected_waste_cost"].sum()), 2),
                "total_expected_shortage_cost": round(float(plan["expected_shortage_cost"].sum()), 2),
            }
        )
        if mult in (0.5, 2.0):
            for _, r in plan.iterrows():
                item_matrix_rows.append(
                    {
                        "shortage_multiplier": mult,
                        "item_id": r["item_id"],
                        "critical_fractile": r["critical_fractile"],
                        "recommended_prep_qty": int(r["recommended_prep_qty"]),
                        "expected_waste_cost": r["expected_waste_cost"],
                        "expected_shortage_cost": r["expected_shortage_cost"],
                    }
                )

    qtys = [r["total_recommended_prep_qty"] for r in sweep_rows]
    wastes = [r["total_expected_waste_units"] for r in sweep_rows]
    shortages = [r["total_expected_shortage_units"] for r in sweep_rows]
    cfs = [r["mean_critical_fractile"] for r in sweep_rows]

    passed = (
        (qtys[0] < qtys[1] < qtys[2])
        and (cfs[0] < cfs[1] < cfs[2])
        and (wastes[0] <= wastes[1] <= wastes[2])
        and (shortages[0] >= shortages[1] >= shortages[2])
    )

    # Generate Figure 6: Shortage Penalty Sensitivity Trade-off Curve
    fig6_path = p.figures_dir / "fig6_shortage_penalty_tradeoff.png"
    fig, ax1 = plt.subplots(figsize=(8.8, 4.5))
    ax1.plot(multipliers, wastes, marker="o", color="#e07a5f", linewidth=2, label="Expected Waste Units")
    ax1.plot(multipliers, shortages, marker="s", color="#3d405b", linewidth=2, label="Expected Unmet Demand (Shortage) Units")
    ax1.set_xlabel("Mentor Shortage Penalty Multiplier (x)")
    ax1.set_ylabel("Expected Units per Service Day")
    ax1.set_title(f"Fig 6. Acceptance Test AT-03: Shortage Penalty Trade-off ({next_date})")

    ax2 = ax1.twinx()
    ax2.plot(multipliers, qtys, marker="^", linestyle="--", color="#2a9d8f", linewidth=2, label="Total Prep Qty")
    ax2.set_ylabel("Total Recommended Prep Quantity (Units)", color="#2a9d8f")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig6_path, dpi=180)
    plt.close(fig)

    return {
        "test_id": "AT-03",
        "condition": "Mentor changes shortage penalty",
        "expected_evidence": "Show impact on quantity and expected cost trade-off.",
        "passed": passed,
        "target_date": next_date,
        "sweep_summary": sweep_rows,
        "figure_path": str(fig6_path),
    }


def run_all_acceptance_tests(
    ledger_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    artifact: dict[str, Any],
    paths: ProjectPaths | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute AT-01, AT-02, AT-03 and save structured logs and markdown evidence."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()

    at01 = run_at01_censoring_check(ledger_df, artifact)
    at02 = run_at02_event_cancellation(ledger_df, calendar_df, artifact, paths=p)
    at03 = run_at03_shortage_penalty_sensitivity(ledger_df, calendar_df, artifact, paths=p)

    all_passed = bool(at01["passed"] and at02["passed"] and at03["passed"])
    payload = {
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "model_version": artifact.get("model_version", "demand_model_v1"),
        "selected_model_name": artifact.get("selected_model_name", "unknown"),
        "all_acceptance_tests_passed": all_passed,
        "results": [at01, at02, at03],
    }

    if save_outputs:
        with (p.reports_dir / "acceptance_test_logs.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        at02_df = pd.DataFrame(at02["per_item_comparison"])
        at03_df = pd.DataFrame(at03["sweep_summary"])
        evidence_md = f"""# Acceptance Test Evidence (AT-01, AT-02, AT-03)

- **Executed At**: `{payload['executed_at']}`
- **Model Artifact**: `{payload['model_version']}` (`{payload['selected_model_name']}`)
- **Overall Status**: **{'PASS' if all_passed else 'FAIL'}**

## AT-01: Best-Selling Item Early Sell-Out & Censoring
- **Status**: **{'PASS' if at01['passed'] else 'FAIL'}**
- **Checks**: `{json.dumps(at01['checks'])}`
- **Summary Metrics**: `{json.dumps(at01['metrics'])}`

## AT-02: Planned Event Cancellation (`{at02['target_date']}`)
- **Status**: **{'PASS' if at02['passed'] else 'FAIL'}**
- **Summary**: `{json.dumps(at02['metrics'])}`

{df_to_markdown(at02_df)}

## AT-03: Mentor Shortage Penalty Sensitivity (`{at03['target_date']}`)
- **Status**: **{'PASS' if at03['passed'] else 'FAIL'}**

{df_to_markdown(at03_df)}

- **Trade-off Curve**: `reports/figures/fig6_shortage_penalty_tradeoff.png`
"""
        (p.reports_dir / "acceptance_test_evidence.md").write_text(evidence_md, encoding="utf-8")

    return payload
