"""Sidebar scenario controls shared across all pages."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from app.services.planner_service import AppContext, refresh_full_plan


@dataclass(frozen=True)
class ScenarioSelection:
    """User-selected planning date and what-if operational parameters."""

    target_date: str
    event_override: int | None
    weather_override: str | None
    shortage_mult: float
    waste_mult: float
    strict_perishability: bool
    day_type_label: str
    event_name_label: str


def render_sidebar(ctx: AppContext) -> ScenarioSelection:
    """Render sidebar controls with modern pill controls and return active scenario settings."""
    with st.sidebar:
        st.markdown("### Kitchen Scenario Controls")

        future_dates = sorted(
            ctx.calendar_df.loc[
                ctx.calendar_df["service_date"] > ctx.ledger_df["service_date"].max(),
                "service_date",
            ].tolist()
        )
        all_dates = future_dates if future_dates else sorted(ctx.calendar_df["service_date"].tail(7).tolist())
        default_idx = min(2, len(all_dates) - 1)
        target_date = st.selectbox("Service Date", options=all_dates, index=default_idx)

        cal_row = ctx.calendar_df.loc[ctx.calendar_df["service_date"] == target_date].iloc[0]
        day_type_label = str(cal_row["day_type"])
        event_name_label = str(cal_row["event_name"])
        st.caption(f"Calendar: **{day_type_label}** · Event: **{event_name_label}**")

        event_choice = st.segmented_control(
            "Planned Campus Event",
            options=["Default", "Active", "Cancelled"],
            default="Default",
        )
        event_override: int | None = None
        if event_choice == "Active":
            event_override = 1
        elif event_choice == "Cancelled":
            event_override = 0

        weather_choice = st.segmented_control(
            "Weather Forecast",
            options=["Default", "Clear", "Humid", "Rainy"],
            default="Default",
        )
        weather_override = None if weather_choice in (None, "Default") else str(weather_choice)

        st.divider()
        st.markdown("### Cost & Shelf-Life Weights")
        shortage_mult = st.slider("Shortage Penalty Weight", min_value=0.5, max_value=2.5, value=1.0, step=0.25)
        waste_mult = st.slider("Waste Penalty Weight", min_value=0.5, max_value=2.5, value=1.0, step=0.25)
        strict_perishability = st.toggle(
            "Strict Single-Slot Shelf Life",
            value=False,
            help="Treat every item as single-service perishable with zero carryover.",
        )

        st.divider()
        if st.button("Refresh Ledger & Forecasts", width="stretch", type="primary"):
            with st.spinner("Refreshing sales ledger, demand forecasts, and simulations..."):
                refresh_full_plan(ctx.paths)
            st.success("All plans refreshed.")
            st.rerun()

    return ScenarioSelection(
        target_date=target_date,
        event_override=event_override,
        weather_override=weather_override,
        shortage_mult=shortage_mult,
        waste_mult=waste_mult,
        strict_perishability=strict_perishability,
        day_type_label=day_type_label,
        event_name_label=event_name_label,
    )
