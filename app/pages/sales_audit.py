"""Page 4: Inventory reconciliation audit, early sell-outs, and manual closure corrections."""

from __future__ import annotations

import streamlit as st

from app.components.sidebar import ScenarioSelection
from app.components.styles import render_kpi_card, render_page_banner
from app.services.planner_service import (
    AppContext,
    get_closure_table,
    get_reconciliation_summary,
    persist_closure_and_reconcile,
)


def render_sales_audit_page(ctx: AppContext, scenario: ScenarioSelection) -> None:
    """Render inventory balance checks, stock-out log, and manual closure form."""
    del scenario
    render_page_banner(
        title="Sales Audit & Closure Corrections",
        subtitle="Verify prepared = sold + leftover + logged disposal, review early sell-outs, and adjust closure days",
        badge_text="42-Day Ledger Audit",
    )

    rec_summary = get_reconciliation_summary(ctx)

    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        render_kpi_card("Exact Matches", f"{rec_summary['reconciled_exact_count']}", "prepared = sold + leftover")
    with rc2:
        render_kpi_card("Logged Disposals", f"{rec_summary['reconciled_with_disposal_count']}", "Documented kitchen spills", accent="slate")
    with rc3:
        render_kpi_card("Flagged Mismatches", f"{rec_summary['mismatch_flagged_count']}", "Needs supervisor review", accent="rose")
    with rc4:
        render_kpi_card("Early Sell-Outs", f"{rec_summary['censored_service_count']}", f"{rec_summary['censored_rate_pct']}% of ledger", accent="amber")

    filter_opt = st.segmented_control(
        "Filter Audit Records",
        options=["All Rows", "Flagged Mismatches", "Early Sell-Outs", "Closed Days"],
        default="All Rows",
    )
    view_df = ctx.ledger_df.copy()
    if filter_opt == "Flagged Mismatches":
        view_df = view_df.loc[view_df["reconciliation_status"] == "MISMATCH_FLAGGED"]
    elif filter_opt == "Early Sell-Outs":
        view_df = view_df.loc[view_df["is_censored"].astype(bool)]
    elif filter_opt == "Closed Days":
        view_df = view_df.loc[view_df["is_closed_day"].astype(bool)]

    ledger_display = view_df[
        [
            "service_date",
            "meal_slot",
            "item_id",
            "units_prepared",
            "units_sold",
            "leftover_units",
            "documented_disposal_units",
            "reconciliation_diff",
            "reconciliation_status",
            "is_censored",
            "estimated_unconstrained_demand",
            "is_closed_day",
            "notes",
        ]
    ].rename(
        columns={
            "service_date": "Service Date",
            "meal_slot": "Meal Slot",
            "item_id": "Item ID",
            "units_prepared": "Prepared",
            "units_sold": "Sold",
            "leftover_units": "Leftover",
            "documented_disposal_units": "Logged Disposal",
            "reconciliation_diff": "Balance Diff",
            "reconciliation_status": "Audit Status",
            "is_censored": "Sold Out Early",
            "estimated_unconstrained_demand": "Est. True Demand",
            "is_closed_day": "Closed Day",
            "notes": "Notes",
        }
    )
    st.dataframe(ledger_display, width="stretch", hide_index=True)

    st.markdown("#### Manual Unusual Closure Day Correction")
    closures_df = get_closure_table(ctx.paths)
    st.dataframe(closures_df, width="stretch", hide_index=True)

    with st.container(border=True):
        with st.form("closure_override_form"):
            cc1, cc2, cc3 = st.columns(3)
            hist_dates = sorted(ctx.ledger_df["service_date"].unique().tolist())
            cls_date = cc1.selectbox("Historical Date to Correct", options=hist_dates)
            cls_state = cc2.selectbox("Mark as Closed?", options=[True, False], index=0)
            cls_reason = cc3.text_input("Closure Reason", value="Campus power/water shutdown")
            if st.form_submit_button("Apply Closure Correction & Reconcile", type="primary"):
                persist_closure_and_reconcile(
                    paths=ctx.paths,
                    service_date=cls_date,
                    is_closed=bool(cls_state),
                    reason=cls_reason,
                )
                st.success(f"Updated closure status for {cls_date}. Click 'Refresh Ledger & Forecasts' in the sidebar to update plans.")
                st.rerun()
