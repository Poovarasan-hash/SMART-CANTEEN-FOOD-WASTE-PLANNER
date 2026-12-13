"""Page 2: Daily prep recommendations, uncertainty bands, and manager overrides."""

from __future__ import annotations

import altair as alt
import streamlit as st

from app.components.sidebar import ScenarioSelection
from app.components.styles import render_kpi_card, render_page_banner
from app.services.planner_service import AppContext, get_daily_prep_plan, persist_manager_override


def render_daily_prep_page(ctx: AppContext, scenario: ScenarioSelection) -> None:
    """Render next-service prep plan, demand uncertainty chart, and manager override form."""
    render_page_banner(
        title="Daily Prep Plan & Manager Overrides",
        subtitle=f"Item-level batch recommendations and uncertainty bands for {scenario.target_date}",
        badge_text=f"{scenario.day_type_label} · {scenario.event_name_label}",
    )

    merged_plan = get_daily_prep_plan(
        ctx=ctx,
        target_date=scenario.target_date,
        event_override=scenario.event_override,
        weather_override=scenario.weather_override,
        shortage_mult=scenario.shortage_mult,
        waste_mult=scenario.waste_mult,
        strict_perishability=scenario.strict_perishability,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Suggested Prep", f"{int(merged_plan['recommended_prep_qty'].sum()):,} u", "Cost-optimal rule")
    with c2:
        render_kpi_card("Final Prep", f"{int(merged_plan['final_prep_qty'].sum()):,} u", f"{int(merged_plan['is_overridden'].sum())} manual override(s)", accent="slate")
    with c3:
        render_kpi_card("Expected Waste Cost", f"{ctx.currency} {merged_plan['final_expected_waste_cost'].sum():,.2f}", "Unsold leftover risk", accent="amber")
    with c4:
        render_kpi_card("Expected Shortage Cost", f"{ctx.currency} {merged_plan['final_expected_shortage_cost'].sum():,.2f}", "Unmet demand risk", accent="rose")

    slot_filter = st.segmented_control(
        "Filter by Meal Slot",
        options=["All Slots", "Breakfast", "Lunch", "Snacks"],
        default="All Slots",
    )
    filtered = merged_plan if slot_filter in (None, "All Slots") else merged_plan.loc[merged_plan["meal_slot"] == slot_filter]

    display_df = filtered[
        [
            "meal_slot",
            "item_id",
            "item_name",
            "perishability_tier",
            "pred_p10",
            "pred_p50",
            "pred_p90",
            "critical_fractile",
            "recommended_prep_qty",
            "final_prep_qty",
            "is_overridden",
            "guardrail_note",
            "override_safety_warning",
        ]
    ].rename(
        columns={
            "meal_slot": "Meal Slot",
            "item_id": "Item ID",
            "item_name": "Menu Item",
            "perishability_tier": "Perishability",
            "pred_p10": "Low (P10)",
            "pred_p50": "Expected",
            "pred_p90": "High (P90)",
            "critical_fractile": "Service Ratio",
            "recommended_prep_qty": "Suggested Prep",
            "final_prep_qty": "Final Prep",
            "is_overridden": "Overridden",
            "guardrail_note": "Shelf-Life Rule",
            "override_safety_warning": "Safety Check",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.markdown("#### Demand Range vs. Final Prep Comparison")
    chart_long = filtered[["item_name", "pred_p10", "pred_p50", "pred_p90", "final_prep_qty"]].melt(
        id_vars="item_name",
        value_vars=["pred_p10", "pred_p50", "final_prep_qty", "pred_p90"],
        var_name="Series",
        value_name="Units",
    )
    series_labels = {
        "pred_p10": "Low Est. (P10)",
        "pred_p50": "Expected Demand",
        "final_prep_qty": "Final Prep",
        "pred_p90": "High Est. (P90)",
    }
    chart_long["Series"] = chart_long["Series"].map(series_labels)
    grouped_chart = (
        alt.Chart(chart_long)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("item_name:N", title="Menu Item", axis=alt.Axis(labelAngle=-18)),
            y=alt.Y("Units:Q", title="Units"),
            xOffset="Series:N",
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Low Est. (P10)", "Expected Demand", "Final Prep", "High Est. (P90)"],
                    range=["#94a3b8", "#334155", "#0f766e", "#f59e0b"],
                ),
            ),
            tooltip=["item_name:N", "Series:N", "Units:Q"],
        )
        .properties(height=340)
    )
    st.altair_chart(grouped_chart, width="stretch")

    st.markdown("#### Manager Manual Override")
    with st.container(border=True):
        with st.form("manager_override_form"):
            oc1, oc2, oc3 = st.columns(3)
            sel_item = oc1.selectbox("Menu Item to Override", options=merged_plan["item_id"].tolist())
            cur_row = merged_plan.loc[merged_plan["item_id"] == sel_item].iloc[0]
            new_qty = oc2.number_input(
                f"Override Quantity (Safe cap: {int(cur_row['max_safe_prep'])})",
                min_value=0,
                max_value=max(500, int(cur_row["final_prep_qty"]) + 100),
                value=int(cur_row["final_prep_qty"]),
                step=1,
            )
            ovr_reason = oc3.text_input("Manager Rationale", value="Local hostel turnout observation")
            if st.form_submit_button("Save Manager Override", type="primary"):
                persist_manager_override(
                    paths=ctx.paths,
                    service_date=scenario.target_date,
                    meal_slot=str(cur_row["meal_slot"]),
                    item_id=sel_item,
                    suggested_qty=int(cur_row["recommended_prep_qty"]),
                    override_qty=int(new_qty),
                    reason=ovr_reason,
                )
                if int(new_qty) > int(cur_row["max_safe_prep"]):
                    st.warning(
                        f"Saved override ({new_qty}), but shelf-life guardrail flagged: exceeds max safe batch {int(cur_row['max_safe_prep'])}."
                    )
                else:
                    st.success(f"Saved override for {sel_item} on {scenario.target_date}: {new_qty} units.")
                st.rerun()
