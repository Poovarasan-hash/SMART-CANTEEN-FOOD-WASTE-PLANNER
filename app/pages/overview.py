"""Page 1: Executive Kitchen Overview."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components.sidebar import ScenarioSelection
from app.components.styles import render_kpi_card, render_page_banner
from app.services.planner_service import (
    AppContext,
    get_daily_prep_plan,
    get_policy_simulation,
    get_reconciliation_summary,
)


def render_overview_page(ctx: AppContext, scenario: ScenarioSelection) -> None:
    """Render high-level daily prep summary, meal slot breakdown, and cost savings overview."""
    render_page_banner(
        title="Smart Canteen Food Waste Planner",
        subtitle=f"Kitchen Overview for {scenario.target_date} ({scenario.day_type_label}) · Currency: {ctx.currency}",
        badge_text="Campus Kitchen Operations",
    )

    plan_df = get_daily_prep_plan(
        ctx=ctx,
        target_date=scenario.target_date,
        event_override=scenario.event_override,
        weather_override=scenario.weather_override,
        shortage_mult=scenario.shortage_mult,
        waste_mult=scenario.waste_mult,
        strict_perishability=scenario.strict_perishability,
    )
    sim_res = get_policy_simulation(
        ctx=ctx,
        shortage_mult=scenario.shortage_mult,
        waste_mult=scenario.waste_mult,
        strict_perishability=scenario.strict_perishability,
    )
    rec_summary = get_reconciliation_summary(ctx)

    smart_row = sim_res["summary_df"].loc[sim_res["summary_df"]["policy"] == "3. Smart Cost-Balanced Plan"].iloc[0]
    total_prep = int(plan_df["final_prep_qty"].sum())
    exp_waste = float(plan_df["final_expected_waste_cost"].sum())
    exp_shortage = float(plan_df["final_expected_shortage_cost"].sum())
    savings_pct = float(smart_row["savings_vs_baseline_pct"])
    savings_amt = float(smart_row["savings_vs_baseline"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Total Prep Today",
            f"{total_prep:,} units",
            f"Across {len(plan_df)} menu items ({int(plan_df['is_overridden'].sum())} overrides)",
            accent="",
        )
    with col2:
        render_kpi_card(
            "Expected Waste Exposure",
            f"{ctx.currency} {exp_waste:,.0f}",
            f"Shortage exposure: {ctx.currency} {exp_shortage:,.0f}",
            accent="amber",
        )
    with col3:
        render_kpi_card(
            "7-Day Cost Savings",
            f"{savings_pct:.1f}%",
            f"{ctx.currency} {savings_amt:,.0f} saved vs. rolling avg",
            accent="",
        )
    with col4:
        render_kpi_card(
            "Audit Ledger Health",
            f"{rec_summary['reconciled_exact_count']}/{rec_summary['total_rows']}",
            f"{rec_summary['mismatch_flagged_count']} flagged · {rec_summary['censored_service_count']} early sell-outs",
            accent="slate",
        )

    st.markdown("#### Service Slot Prep Breakdown")
    slot_cols = st.columns(3)
    for idx, slot in enumerate(["Breakfast", "Lunch", "Snacks"]):
        sub = plan_df.loc[plan_df["meal_slot"] == slot]
        with slot_cols[idx]:
            top_item = sub.sort_values("final_prep_qty", ascending=False).iloc[0] if not sub.empty else None
            top_text = f"Top item: <b>{top_item['item_name']}</b> ({int(top_item['final_prep_qty'])} u)" if top_item is not None else "No items"
            st.markdown(
                f"""
                <div class="slot-card">
                    <div class="slot-title">{slot}</div>
                    <div class="slot-meta">
                        <strong>{int(sub['final_prep_qty'].sum()):,} units</strong> across {len(sub)} dishes<br/>
                        Expected demand: {sub['pred_p50'].sum():.0f} units<br/>
                        {top_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Planned Prep vs. Expected Demand Range by Dish")
    chart_src = plan_df[["item_name", "meal_slot", "pred_p10", "pred_p50", "pred_p90", "final_prep_qty"]].copy()

    bars = (
        alt.Chart(chart_src)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#0f766e")
        .encode(
            x=alt.X("item_name:N", sort="-y", title="Menu Item", axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("final_prep_qty:Q", title="Units"),
            tooltip=[
                alt.Tooltip("item_name:N", title="Item"),
                alt.Tooltip("meal_slot:N", title="Slot"),
                alt.Tooltip("final_prep_qty:Q", title="Final Prep"),
                alt.Tooltip("pred_p50:Q", title="Expected Demand"),
                alt.Tooltip("pred_p10:Q", title="Low Est. (P10)"),
                alt.Tooltip("pred_p90:Q", title="High Est. (P90)"),
            ],
        )
    )
    range_rule = (
        alt.Chart(chart_src)
        .mark_rule(color="#d97706", strokeWidth=3, opacity=0.85)
        .encode(
            x=alt.X("item_name:N", sort="-y"),
            y="pred_p10:Q",
            y2="pred_p90:Q",
        )
    )
    expected_dot = (
        alt.Chart(chart_src)
        .mark_point(filled=True, size=90, color="#0f172a")
        .encode(
            x=alt.X("item_name:N", sort="-y"),
            y="pred_p50:Q",
        )
    )
    layered = (bars + range_rule + expected_dot).properties(height=360)
    st.altair_chart(layered, width="stretch")
    st.caption("Teal bars show Final Prep Quantity; amber vertical bars span Low-to-High demand estimates (P10–P90); dark dots show Expected Demand.")
