"""Three-policy waste vs. lost-sales cost simulation and NFR-02 disclosures (FR-04, NFR-02)."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from canteen_planner.config import ProjectPaths, load_item_cost_matrix, load_team_config
from canteen_planner.optimizer import recommend_prep_quantities


def _evaluate_policy_quantities(
    df: pd.DataFrame,
    prep_col: str,
    policy_label: str,
    demand_col: str = "estimated_unconstrained_demand",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute realized waste units, lost-sales units, and monetary costs for a given prep policy."""
    work = df.copy()
    prep = work[prep_col].astype(float)
    demand = work[demand_col].astype(float)

    sold = np.minimum(prep, demand)
    waste_units = np.maximum(0.0, prep - demand)
    shortage_units = np.maximum(0.0, demand - prep)

    waste_cost = waste_units * work["waste_penalty_per_unit"].astype(float)
    shortage_cost = shortage_units * work["shortage_penalty_per_unit"].astype(float)
    total_penalty_cost = waste_cost + shortage_cost

    work["policy"] = policy_label
    work["sim_prep_units"] = prep.round(0).astype(int)
    work["sim_sold_units"] = sold.round(0).astype(int)
    work["sim_waste_units"] = waste_units.round(1)
    work["sim_shortage_units"] = shortage_units.round(1)
    work["sim_waste_cost"] = waste_cost.round(2)
    work["sim_lost_sales_cost"] = shortage_cost.round(2)
    work["sim_total_penalty_cost"] = total_penalty_cost.round(2)

    total_demand = float(demand.sum())
    total_sold = float(sold.sum())
    fill_rate_pct = 100.0 * total_sold / max(total_demand, 1.0)
    stockout_events = int((shortage_units > 0).sum())

    summary = {
        "policy": policy_label,
        "services_evaluated": int(len(work)),
        "total_prepared_units": int(prep.sum()),
        "total_demand_units": int(round(total_demand)),
        "total_waste_units": round(float(waste_units.sum()), 1),
        "total_lost_sales_units": round(float(shortage_units.sum()), 1),
        "total_waste_cost": round(float(waste_cost.sum()), 2),
        "total_lost_sales_cost": round(float(shortage_cost.sum()), 2),
        "total_penalty_cost": round(float(total_penalty_cost.sum()), 2),
        "service_fill_rate_pct": round(fill_rate_pct, 2),
        "stockout_item_services": stockout_events,
    }
    return summary, work


def build_cost_assumption_disclosure(
    eval_df: pd.DataFrame,
    items_df: pd.DataFrame,
    team_cfg: dict[str, Any],
    shortage_multiplier: float = 1.0,
    waste_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Declare explicit costs, assumptions, and time horizon (NFR-02)."""
    dates = sorted(eval_df["service_date"].unique().tolist())
    horizon_days = len(dates)
    disclosure = {
        "currency": team_cfg.get("currency_symbol", "INR"),
        "evaluation_start_date": dates[0] if dates else "N/A",
        "evaluation_end_date": dates[-1] if dates else "N/A",
        "active_days_in_horizon": horizon_days,
        "shortage_penalty_multiplier": shortage_multiplier,
        "waste_penalty_multiplier": waste_multiplier,
        "assumptions": [
            "Closed service days flagged via NFR-03 manual overrides are excluded from active demand simulation.",
            "True demand on stock-out censored services uses spot-count-calibrated unconstrained demand estimates.",
            "Waste cost equals leftover_units * waste_penalty_per_unit (incorporating 3-slot carryover salvage for COLD_COFFEE).",
            "Lost-sales cost equals unmet_units * shortage_penalty_per_unit.",
            "All policies strictly respect configured NFR-01 shelf-life and [min_batch_prep, max_safe_prep] safety caps.",
            "No automated microbiological food-safety judgments are performed (SRS Section 04).",
        ],
        "item_cost_table": items_df[
            [
                "item_id",
                "item_name",
                "meal_slot",
                "unit_cost",
                "selling_price",
                "waste_penalty_per_unit",
                "shortage_penalty_per_unit",
                "shelf_life_slots",
                "min_batch_prep",
                "max_safe_prep",
            ]
        ].to_dict(orient="records"),
    }
    return disclosure


def simulate_three_policies(
    holdout_predictions_df: pd.DataFrame,
    shortage_multiplier: float = 1.0,
    waste_multiplier: float = 1.0,
    strict_single_slot_perishability: bool = False,
    paths: ProjectPaths | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Simulate waste cost and lost-sales cost across three policies on the evaluation window (FR-04)."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()
    team_cfg = load_team_config(p)
    items_df = load_item_cost_matrix(p)

    # Apply cost-optimal Newsvendor + NFR-01 guardrails
    opt_df = recommend_prep_quantities(
        holdout_predictions_df,
        items_df=items_df,
        shortage_multiplier=shortage_multiplier,
        waste_multiplier=waste_multiplier,
        strict_single_slot_perishability=strict_single_slot_perishability,
        paths=p,
    )

    # Apply updated effective penalties for simulation under mentor sensitivity variations (AT-03)
    sim_base = opt_df.copy()
    sim_base["waste_penalty_per_unit"] = sim_base["effective_waste_penalty"]
    sim_base["shortage_penalty_per_unit"] = sim_base["effective_shortage_penalty"]

    # Policy 1: Seasonal/Rolling Baseline Mean (clamped to NFR-01 safe bounds)
    sim_base["policy1_baseline_qty"] = np.clip(
        np.round(sim_base["baseline_pred"]),
        sim_base["min_batch_prep"],
        sim_base["max_safe_prep"],
    ).astype(int)

    # Policy 2: Conservative Low-Waste Policy (25th percentile / strict waste avoidance, clamped to NFR-01 bounds)
    conservative_raw = np.round(sim_base["pred_p50"] - 0.674 * sim_base["sigma_eff"])
    sim_base["policy2_conservative_qty"] = np.clip(
        conservative_raw,
        sim_base["min_batch_prep"],
        sim_base["max_safe_prep"],
    ).astype(int)

    # Policy 3: Cost-Optimal Censoring-Aware ML + Newsvendor + Guardrails
    sim_base["policy3_optimal_qty"] = sim_base["recommended_prep_qty"].astype(int)

    s1, d1 = _evaluate_policy_quantities(sim_base, "policy1_baseline_qty", "1. Rolling Baseline Mean")
    s2, d2 = _evaluate_policy_quantities(sim_base, "policy2_conservative_qty", "2. Low-Waste Conservative (P25)")
    s3, d3 = _evaluate_policy_quantities(sim_base, "policy3_optimal_qty", "3. Cost-Optimal Censoring-Aware ML")

    # Also compute historical actual canteen practice as reference benchmark
    s_hist, _ = _evaluate_policy_quantities(sim_base, "units_prepared", "0. Historical Actual Practice (Ref)")

    summary_df = pd.DataFrame([s1, s2, s3, s_hist])
    baseline_cost = float(s1["total_penalty_cost"])
    summary_df["savings_vs_baseline"] = (baseline_cost - summary_df["total_penalty_cost"]).round(2)
    summary_df["savings_vs_baseline_pct"] = (
        100.0 * summary_df["savings_vs_baseline"] / max(baseline_cost, 1.0)
    ).round(2)

    disclosure = build_cost_assumption_disclosure(
        eval_df=sim_base,
        items_df=items_df,
        team_cfg=team_cfg,
        shortage_multiplier=shortage_multiplier,
        waste_multiplier=waste_multiplier,
    )

    # Visualization 5: Stacked Bar Chart of Waste Cost vs Lost-Sales Cost under the 3 policies
    fig5_path = p.figures_dir / "fig5_three_policy_cost_simulation.png"
    three_only = summary_df.iloc[:3].copy()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(three_only))
    w = 0.5
    b1 = ax.bar(x, three_only["total_waste_cost"], width=w, color="#e07a5f", label="Waste Cost")
    b2 = ax.bar(
        x,
        three_only["total_lost_sales_cost"],
        width=w,
        bottom=three_only["total_waste_cost"],
        color="#3d405b",
        label="Lost-Sales (Shortage) Cost",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(three_only["policy"], fontsize=9)
    ax.set_ylabel(f"Total Penalty Cost ({disclosure['currency']})")
    ax.set_title(
        f"Fig 5. Three-Policy Cost Simulation ({disclosure['evaluation_start_date']} to {disclosure['evaluation_end_date']})"
    )
    for idx_i in range(len(three_only)):
        tot = float(three_only.iloc[idx_i]["total_penalty_cost"])
        fill = float(three_only.iloc[idx_i]["service_fill_rate_pct"])
        ax.text(idx_i, tot + tot * 0.02, f"Total: {tot:.0f}\nFill: {fill:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, float(three_only["total_penalty_cost"].max()) * 1.18)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig5_path, dpi=180)
    plt.close(fig)

    if save_outputs:
        summary_df.to_csv(p.reports_dir / "scenario_simulation.csv", index=False)
        items_cost_df = pd.DataFrame(disclosure["item_cost_table"])
        items_cost_df["horizon_days"] = disclosure["active_days_in_horizon"]
        items_cost_df["currency"] = disclosure["currency"]
        items_cost_df["shortage_multiplier"] = shortage_multiplier
        items_cost_df["waste_multiplier"] = waste_multiplier
        items_cost_df.to_csv(p.reports_dir / "cost_assumptions.csv", index=False)

    detail_df = pd.concat([d1, d2, d3], ignore_index=True)
    return {
        "summary_df": summary_df,
        "detail_df": detail_df,
        "optimized_rows_df": sim_base,
        "disclosure": disclosure,
        "figure_path": str(fig5_path),
    }
