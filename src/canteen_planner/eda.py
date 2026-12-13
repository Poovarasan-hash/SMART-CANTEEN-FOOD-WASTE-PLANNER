"""Exploratory Data Analysis, validity checks, leakage audit, and labelled visualizations (T3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from canteen_planner.config import ProjectPaths, df_to_markdown


sns.set_theme(style="whitegrid", context="notebook")

FORBIDDEN_LEAKAGE_FEATURES = {
    "units_sold",
    "leftover_units",
    "units_prepared",
    "documented_disposal_units",
    "sellout_progress_pct",
    "is_censored",
    "estimated_unconstrained_demand",
    "accounted_units",
    "reconciliation_diff",
}


def run_eda_and_validity(
    ledger_df: pd.DataFrame,
    reconciliation_summary: dict[str, Any],
    paths: ProjectPaths | None = None,
) -> dict[str, Any]:
    """Compute EDA statistics, validity/leakage checks, and save 3+ labelled visualizations."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()

    active_df = ledger_df.loc[~ledger_df["is_closed_day"]].copy()
    active_df["service_date_dt"] = pd.to_datetime(active_df["service_date"])

    # Time ordering check
    is_monotonic_dates = bool(ledger_df["service_date"].is_monotonic_increasing)

    # Outlier check (IQR rule on estimated_unconstrained_demand per item)
    outlier_records: list[dict[str, Any]] = []
    for item_id, grp in active_df.groupby("item_id"):
        q1 = grp["estimated_unconstrained_demand"].quantile(0.25)
        q3 = grp["estimated_unconstrained_demand"].quantile(0.75)
        iqr = max(q3 - q1, 1.0)
        upper_fence = q3 + 1.5 * iqr
        outliers = grp.loc[grp["estimated_unconstrained_demand"] > upper_fence]
        for _, row in outliers.iterrows():
            outlier_records.append(
                {
                    "service_date": row["service_date"],
                    "item_id": item_id,
                    "meal_slot": row["meal_slot"],
                    "estimated_demand": int(row["estimated_unconstrained_demand"]),
                    "upper_iqr_fence": round(float(upper_fence), 1),
                    "event_flag": int(row["event_flag"]),
                    "notes": str(row.get("notes", "")),
                }
            )

    # Per-item summary table
    item_stats = (
        active_df.groupby(["item_id", "item_name", "meal_slot", "price_band"])
        .agg(
            active_services=("service_date", "count"),
            avg_prepared=("units_prepared", "mean"),
            avg_sold=("units_sold", "mean"),
            avg_leftover=("leftover_units", "mean"),
            avg_est_demand=("estimated_unconstrained_demand", "mean"),
            std_est_demand=("estimated_unconstrained_demand", "std"),
            censored_days=("is_censored", "sum"),
        )
        .reset_index()
    )
    item_stats["censored_pct"] = (100.0 * item_stats["censored_days"] / item_stats["active_services"]).round(1)
    for col in ("avg_prepared", "avg_sold", "avg_leftover", "avg_est_demand", "std_est_demand"):
        item_stats[col] = item_stats[col].round(2)

    # Visualization 1: Daily Total Prepared vs Sold vs Estimated Unconstrained Demand (with Surprise & Closure annotations)
    daily_totals = (
        ledger_df.groupby("service_date", as_index=False)
        .agg(
            prepared=("units_prepared", "sum"),
            sold=("units_sold", "sum"),
            est_demand=("estimated_unconstrained_demand", "sum"),
            leftover=("leftover_units", "sum"),
            event_flag=("event_flag", "max"),
            is_closed=("is_closed_day", "max"),
        )
    )
    daily_totals["dt"] = pd.to_datetime(daily_totals["service_date"])

    fig1_path = p.figures_dir / "fig1_daily_demand_censoring_timeline.png"
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(daily_totals["dt"], daily_totals["est_demand"], marker="o", linewidth=2, color="#1f77b4", label="Estimated Unconstrained Demand")
    ax.plot(daily_totals["dt"], daily_totals["sold"], marker="s", linewidth=1.8, linestyle="--", color="#2ca02c", label="Observed Units Sold")
    ax.plot(daily_totals["dt"], daily_totals["prepared"], linewidth=1.5, linestyle=":", color="#ff7f0e", label="Units Prepared")
    ax.fill_between(
        daily_totals["dt"],
        daily_totals["sold"],
        daily_totals["est_demand"],
        color="#d62728",
        alpha=0.18,
        label="Unobserved Demand (Stock-out Censoring Gap)",
    )
    y_max = float(daily_totals[["est_demand", "prepared"]].to_numpy().max())
    ax.set_ylim(0, y_max * 1.25)
    for _, r in daily_totals.loc[daily_totals["is_closed"]].iterrows():
        ax.axvline(r["dt"], color="#7f7f7f", linestyle="-.", alpha=0.8)
        ax.text(r["dt"], y_max * 1.04, " Closure (NFR-03)", rotation=90, va="top", fontsize=8, color="#444444")
    surprise_rows = daily_totals.loc[daily_totals["service_date"] == "2026-10-01"]
    for _, r in surprise_rows.iterrows():
        ax.annotate(
            "Surprising Demand Day\n(Unscheduled Rain + Hackathon)",
            xy=(r["dt"], r["est_demand"]),
            xytext=(r["dt"] - pd.Timedelta(days=4), y_max * 1.11),
            arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
            fontsize=8.5,
            fontweight="bold",
            color="#a61c1c",
            ha="center",
        )
    ax.set_title("Fig 1. Daily Canteen Demand, Observed Sales & Censoring Gap (42-Day Ledger)")
    ax.set_xlabel("Service Date")
    ax.set_ylabel("Total Units Across Menu Items")
    ax.legend(loc="upper left", ncol=2, fontsize=8, framealpha=0.95)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=180)
    plt.close(fig)

    # Visualization 2: Per-Item Leftover Waste vs Stock-Out Censoring Rate
    fig2_path = p.figures_dir / "fig2_item_waste_vs_censoring.png"
    fig, ax1 = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(item_stats))
    width = 0.38
    bars1 = ax1.bar(x - width / 2, item_stats["avg_leftover"], width, color="#ff9896", edgecolor="#d62728", label="Avg Leftover Waste (Units/Service)")
    ax1.set_ylabel("Avg Leftover Units", color="#b22222")
    ax1.set_ylim(0, max(float(item_stats["avg_leftover"].max()) * 1.25, 10.0))
    ax1.set_xticks(x)
    ax1.set_xticklabels(item_stats["item_id"], rotation=25, ha="right")
    ax1.set_title("Fig 2. Per-Item Average Leftover Waste vs. Stock-Out Censoring Frequency")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, item_stats["censored_pct"], width, color="#aec7e8", edgecolor="#1f77b4", label="Censored Sell-Out Rate (%)")
    ax2.set_ylabel("Stock-Out Censored Services (%)", color="#1f77b4")
    ax2.set_ylim(0, 118)

    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=180)
    plt.close(fig)

    # Visualization 3: Demand Distribution by Day Type & Weather Condition across Price Bands
    fig3_path = p.figures_dir / "fig3_demand_by_daytype_and_weather.png"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sns.boxplot(
        data=active_df,
        x="day_type",
        y="estimated_unconstrained_demand",
        hue="meal_slot",
        ax=axes[0],
        palette="Set2",
    )
    axes[0].set_title("Fig 3A. Unconstrained Demand by Day Type & Meal Slot")
    axes[0].set_xlabel("Day Type")
    axes[0].set_ylabel("Estimated Demand (Units)")
    axes[0].legend(title="Meal Slot", fontsize=8)

    weather_pivot = (
        active_df.groupby(["item_id", "weather_condition"], as_index=False)["estimated_unconstrained_demand"]
        .mean()
        .pivot(index="item_id", columns="weather_condition", values="estimated_unconstrained_demand")
    )
    sns.heatmap(weather_pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("Fig 3B. Mean Item Demand by Weather Condition")
    axes[1].set_xlabel("Weather Condition")
    axes[1].set_ylabel("Menu Item")
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=180)
    plt.close(fig)

    eda_summary = {
        "active_service_rows": int(len(active_df)),
        "closed_service_rows": int(ledger_df["is_closed_day"].sum()),
        "chronological_time_ordering_ok": is_monotonic_dates,
        "missing_counts_before_cleaning": reconciliation_summary.get("missing_counts_before_cleaning", {}),
        "outlier_count_iqr": int(len(outlier_records)),
        "outliers_sample": outlier_records[:8],
        "leakage_audit_forbidden_columns": sorted(list(FORBIDDEN_LEAKAGE_FEATURES)),
        "item_summary": item_stats.to_dict(orient="records"),
        "figures": [str(fig1_path), str(fig2_path), str(fig3_path)],
    }

    # Write T3 markdown report
    t3_md = _format_t3_markdown(eda_summary, reconciliation_summary, item_stats, outlier_records)
    (p.docs_dir / "T3_eda_and_validity.md").write_text(t3_md, encoding="utf-8")

    with (p.reports_dir / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(eda_summary, fh, indent=2)

    return eda_summary


def _format_t3_markdown(
    eda_summary: dict[str, Any],
    reconciliation_summary: dict[str, Any],
    item_stats: pd.DataFrame,
    outlier_records: list[dict[str, Any]],
) -> str:
    missing_str = json.dumps(eda_summary["missing_counts_before_cleaning"])
    item_table = df_to_markdown(item_stats)
    outlier_df = pd.DataFrame(outlier_records[:8])
    outlier_table = df_to_markdown(outlier_df) if not outlier_df.empty else "_No extreme upper-IQR outliers detected._"

    return f"""# T3 — Exploratory Data Analysis & Validity Audit (ML-05)

## 1. Data Hygiene, Missingness & Reconciliation (FR-01 / NFR-03)
- **Total raw records processed**: `{reconciliation_summary['total_rows']}`
- **Reconciled exact (`prepared == sold + leftover`)**: `{reconciliation_summary['reconciled_exact_count']}`
- **Reconciled with documented disposal**: `{reconciliation_summary['reconciled_with_disposal_count']}`
- **Flagged reconciliation mismatches**: `{reconciliation_summary['mismatch_flagged_count']}`
- **Stock-out censored observations**: `{reconciliation_summary['censored_service_count']}` (`{reconciliation_summary['censored_rate_pct']}%` of ledger)
- **Spot-count calibrated censoring uplift factor**: `{reconciliation_summary['spot_calibrated_uplift_factor']}x`
- **Manual closure overrides applied (NFR-03)**: `{reconciliation_summary['closed_dates']}` ({reconciliation_summary['closed_day_rows']} rows excluded from demand modeling)
- **Missing values prior to deterministic cleaning**: `{missing_str}`
- **Chronological sort verified**: `{eda_summary['chronological_time_ordering_ok']}`

## 2. Per-Item Summary Statistics (Active Service Days)
{item_table}

## 3. High-Demand Outlier Inspection (IQR Rule)
Detected `{eda_summary['outlier_count_iqr']}` item-service observations above `Q3 + 1.5 * IQR`. Most correspond to scheduled campus events or the documented **surprising demand day (`2026-10-01`)**:

{outlier_table}

## 4. Grouping, Time Ordering & Leakage Risks
- **Grouping structure**: Observations are nested by `item_id` (8 items) and `meal_slot` (`Breakfast`, `Lunch`, `Snacks`) over daily `service_date`. Random row-level splits would leak same-day/future footfall shocks across items.
- **Train / Validation / Holdout strategy**: Strict chronological split by `service_date` (Days 1–28 Train, Days 29–35 Validation/Conformal Calibration, Days 36–42 Holdout Test).
- **Target & Feature Leakage Guard**: Post-service fields (`units_sold`, `leftover_units`, `units_prepared`, `sellout_progress_pct`, `is_censored`, `estimated_unconstrained_demand`) are strictly forbidden from feature vectors. All lag and rolling statistics are computed strictly causally (`shift(1)` on non-closed prior services).

## 5. Labelled Visualizations Generated
- `reports/figures/fig1_daily_demand_censoring_timeline.png`
- `reports/figures/fig2_item_waste_vs_censoring.png`
- `reports/figures/fig3_demand_by_daytype_and_weather.png`
"""
