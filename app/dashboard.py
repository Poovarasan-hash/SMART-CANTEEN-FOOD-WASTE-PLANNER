"""Main Streamlit multi-page entrypoint for the Smart Canteen Food Waste Planner."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.sidebar import ScenarioSelection, render_sidebar  # noqa: E402
from app.components.styles import inject_app_styles  # noqa: E402
from app.pages.accuracy_checks import render_accuracy_checks_page  # noqa: E402
from app.pages.cost_simulator import render_cost_simulator_page  # noqa: E402
from app.pages.daily_prep import render_daily_prep_page  # noqa: E402
from app.pages.overview import render_overview_page  # noqa: E402
from app.pages.sales_audit import render_sales_audit_page  # noqa: E402
from app.services.planner_service import AppContext, ensure_app_ready, load_app_context  # noqa: E402
from canteen_planner.config import ProjectPaths  # noqa: E402


st.set_page_config(
    page_title="Smart Canteen Food Waste Planner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _make_page_callable(
    render_fn: Callable[[AppContext, ScenarioSelection], None],
    slug: str,
    ctx: AppContext,
    scenario: ScenarioSelection,
) -> Callable[[], None]:
    def _runner() -> None:
        render_fn(ctx, scenario)

    _runner.__name__ = f"page_{slug.replace('-', '_')}"
    return _runner


def main(paths: ProjectPaths | None = None, execute_all_pages: bool = False) -> None:
    """Initialize app context, sidebar scenario state, and multi-page navigation."""
    inject_app_styles()
    ctx = load_app_context(paths=paths)
    scenario = render_sidebar(ctx)

    page_specs = [
        ("Overview", "overview", ":material/home:", render_overview_page, True),
        ("Daily Prep & Overrides", "daily-prep", ":material/restaurant_menu:", render_daily_prep_page, False),
        ("Cost Policy Simulator", "cost-simulator", ":material/payments:", render_cost_simulator_page, False),
        ("Sales Audit & Closures", "sales-audit", ":material/fact_check:", render_sales_audit_page, False),
        ("Accuracy & Checks", "accuracy-checks", ":material/analytics:", render_accuracy_checks_page, False),
    ]

    if execute_all_pages:
        for _, _, _, render_fn, _ in page_specs:
            render_fn(ctx, scenario)
        return

    pages = [
        st.Page(
            _make_page_callable(render_fn, url_path, ctx, scenario),
            title=title,
            url_path=url_path,
            icon=icon,
            default=is_default,
        )
        for title, url_path, icon, render_fn, is_default in page_specs
    ]
    nav = st.navigation(pages, position="sidebar")
    nav.run()


if __name__ == "__main__":
    main()
