"""Page 3: Three-policy waste vs. lost-sales cost simulator."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components.sidebar import ScenarioSelection
from app.components.styles import render_page_banner
from app.services.planner_service import AppContext, get_policy_simulation


def render_cost_simulator_page(ctx: AppContext, scenario: ScenarioSelection) -> None:
    """Render three-policy cost simulation cards, Altair stacked chart, and cost disclosures."""
    render_page_banner(
        title="Cost Policy Simulator",
        subtitle="Compare waste vs. lost-sales cost across three prep strategies over the 7-day holdout horizon",
        badge_text=f"Shortage {scenario.shortage_mult}x · Waste {scenario.waste_mult}x",
    )

    sim_res = get_policy_simulation(
        ctx=ctx,
        shortage_mult=scenario.shortage_mult,
        waste_mult=scenario.waste_mult,
        strict_perishability=scenario.strict_perishability,
    )
    summary_df = sim_res["summary_df"]

    st.markdown("#### Strategy Comparison")
    three_policies = summary_df.iloc[:3]
    card_cols = st.columns(3)
    for idx, (_, row) in enumerate(three_policies.iterrows()):
        is_winner = str(row["policy"]).startswith("3.")
        card_cls = "policy-card winner" if is_winner else "policy-card"
        badge = "RECOMMENDED" if is_winner else "BENCHMARK"
        savings = float(row["savings_vs_baseline"])
        savings_pct = float(row["savings_vs_baseline_pct"])
        savings_text = f"+{ctx.currency} {savings:,.0f} ({savings_pct:.1f}%)" if savings >= 0 else f"-{ctx.currency} {abs(savings):,.0f} ({savings_pct:.1f}%)"
        with card_cols[idx]:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="kpi-label">{badge}</div>
                    <div style="font-size:1.05rem;font-weight:700;color:#0f172a;margin-bottom:0.4rem;">{row['policy']}</div>
                    <div class="kpi-value">{ctx.currency} {float(row['total_penalty_cost']):,.0f}</div>
                    <div class="kpi-sub">
                        Waste: {ctx.currency} {float(row['total_waste_cost']):,.0f} · Lost Sales: {ctx.currency} {float(row['total_lost_sales_cost']):,.0f}<br/>
                        Fill Rate: <strong>{float(row['service_fill_rate_pct']):.1f}%</strong> · Savings vs Avg: <strong>{savings_text}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Waste vs. Lost-Sales Cost Breakdown")
    stacked_src = three_policies[["policy", "total_waste_cost", "total_lost_sales_cost"]].melt(
        id_vars="policy",
        value_vars=["total_waste_cost", "total_lost_sales_cost"],
        var_name="Cost Type",
        value_name="Amount",
    )
    stacked_src["Cost Type"] = stacked_src["Cost Type"].map(
        {
            "total_waste_cost": "Waste Cost",
            "total_lost_sales_cost": "Lost-Sales Cost",
        }
    )
    cost_chart = (
        alt.Chart(stacked_src)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=68)
        .encode(
            x=alt.X("policy:N", title="Prep Strategy", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Amount:Q", title=f"Total Penalty Cost ({ctx.currency})"),
            color=alt.Color(
                "Cost Type:N",
                scale=alt.Scale(domain=["Waste Cost", "Lost-Sales Cost"], range=["#f59e0b", "#0f766e"]),
            ),
            tooltip=["policy:N", "Cost Type:N", alt.Tooltip("Amount:Q", format=",.0f")],
        )
        .properties(height=340)
    )
    st.altair_chart(cost_chart, width="stretch")

    summary_display = summary_df.rename(
        columns={
            "policy": "Prep Policy",
            "services_evaluated": "Services",
            "total_prepared_units": "Prepared Units",
            "total_demand_units": "Estimated Demand",
            "total_waste_units": "Waste Units",
            "total_lost_sales_units": "Shortage Units",
            "total_waste_cost": f"Waste Cost ({ctx.currency})",
            "total_lost_sales_cost": f"Lost-Sales Cost ({ctx.currency})",
            "total_penalty_cost": f"Total Cost ({ctx.currency})",
            "service_fill_rate_pct": "Fill Rate (%)",
            "stockout_item_services": "Stock-Outs",
            "savings_vs_baseline": f"Savings vs. Rolling Avg ({ctx.currency})",
            "savings_vs_baseline_pct": "Savings (%)",
        }
    )
    st.dataframe(summary_display, width="stretch", hide_index=True)

    disc = sim_res["disclosure"]
    with st.expander("Declared Costs, Assumptions & Planning Horizon", expanded=True):
        st.markdown(
            f"- **Currency:** `{disc['currency']}`\n"
            f"- **Evaluation Horizon:** `{disc['evaluation_start_date']}` to `{disc['evaluation_end_date']}` "
            f"(`{disc['active_days_in_horizon']}` active days)\n"
            f"- **Active Sensitivity:** Shortage Weight `{scenario.shortage_mult}x` | "
            f"Waste Weight `{scenario.waste_mult}x` | Strict Single-Slot Shelf Life: `{scenario.strict_perishability}`"
        )
        for assumption in disc["assumptions"]:
            st.write(f"- {assumption}")
        cost_table = pd.DataFrame(disc["item_cost_table"]).rename(
            columns={
                "item_id": "Item ID",
                "item_name": "Menu Item",
                "meal_slot": "Meal Slot",
                "unit_cost": "Unit Cost",
                "selling_price": "Selling Price",
                "waste_penalty_per_unit": "Waste Penalty / Unit",
                "shortage_penalty_per_unit": "Shortage Penalty / Unit",
                "shelf_life_slots": "Shelf-Life Slots",
                "min_batch_prep": "Min Batch",
                "max_safe_prep": "Max Safe Cap",
            }
        )
        st.dataframe(cost_table, width="stretch", hide_index=True)
