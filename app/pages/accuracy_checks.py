"""Page 5: Forecast accuracy comparisons and operational scenario checks."""

from __future__ import annotations

import altair as alt
import streamlit as st

from app.components.sidebar import ScenarioSelection
from app.components.styles import render_kpi_card, render_page_banner
from app.services.planner_service import AppContext, get_accuracy_tables, get_scenario_checks


def render_accuracy_checks_page(ctx: AppContext, scenario: ScenarioSelection) -> None:
    """Render forecasting method comparison, per-item accuracy, and operational scenario checks."""
    del scenario
    render_page_banner(
        title="Forecast Accuracy & Scenario Checks",
        subtitle="7-day holdout verification across forecasting methods and automated operational checks",
        badge_text="Chronological Holdout",
    )

    display_results, by_item_df = get_accuracy_tables(ctx)

    best_row = display_results.iloc[0]
    rolling_row = display_results.loc[display_results["Forecasting Method"] == "Seasonal Rolling Average"].iloc[0]
    naive_row = display_results.loc[display_results["Forecasting Method"] == "Uncorrected Sales Average"].iloc[0]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Best Planner MAE",
            f"{float(best_row['Holdout MAE']):.2f} units",
            f"{best_row['Forecasting Method']} ({float(best_row['Error Rate (%)']):.1f}% error)",
        )
    with k2:
        render_kpi_card(
            "Rolling Average MAE",
            f"{float(rolling_row['Holdout MAE']):.2f} units",
            f"Baseline error rate: {float(rolling_row['Error Rate (%)']):.1f}%",
            accent="amber",
        )
    with k3:
        render_kpi_card(
            "Uncorrected Sales Bias",
            f"{float(naive_row['Average Bias']):.1f} units",
            f"MAE {float(naive_row['Holdout MAE']):.2f} when ignoring early sell-outs",
            accent="rose",
        )

    st.markdown("#### Holdout Error Comparison Across Forecasting Methods")
    mae_chart = (
        alt.Chart(display_results)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            y=alt.Y("Forecasting Method:N", sort="x", title=""),
            x=alt.X("Holdout MAE:Q", title="Mean Absolute Error (Units)"),
            color=alt.condition(
                alt.datum["Accounts for Sell-Outs"] == "Yes",
                alt.value("#0f766e"),
                alt.value("#e11d48"),
            ),
            tooltip=["Forecasting Method:N", "Accounts for Sell-Outs:N", "Holdout MAE:Q", "Error Rate (%):Q", "Average Bias:Q"],
        )
        .properties(height=240)
    )
    st.altair_chart(mae_chart, width="stretch")

    st.dataframe(display_results, width="stretch", hide_index=True)

    if by_item_df is not None:
        st.markdown("#### Per-Item Accuracy & Confidence Range Coverage")
        st.dataframe(by_item_df, width="stretch", hide_index=True)

    st.markdown("#### Operational Scenario Checks")
    for check in get_scenario_checks(ctx):
        with st.container(border=True):
            st.markdown(f"**{check['title']}** — `:green[{check['status']}]`" if check["status"] == "PASS" else f"**{check['title']}** — `:red[{check['status']}]`")
            st.caption(check["summary"])
            if "details" in check:
                cols = st.columns(min(3, len(check["details"])))
                for idx, (label, val) in enumerate(check["details"].items()):
                    cols[idx % len(cols)].metric(label, str(val))
            if "table" in check:
                st.dataframe(check["table"], width="stretch", hide_index=True)
