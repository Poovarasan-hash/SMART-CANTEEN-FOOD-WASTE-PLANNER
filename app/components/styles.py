"""Polished Food-Tech light UI styling, KPI cards, and layout components."""

from __future__ import annotations

import streamlit as st


def inject_app_styles() -> None:
    """Apply clean modern dashboard styling across all pages."""
    st.markdown(
        """
        <style>
        /* Layout & typography */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        [data-testid="stSidebarNav"] {
            padding-top: 0.75rem;
        }
        [data-testid="stSidebarNavLink"] {
            border-radius: 8px;
            margin-bottom: 2px;
            font-weight: 500;
        }
        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background-color: #ecfdf5 !important;
            color: #065f46 !important;
            font-weight: 600 !important;
        }

        /* Hero banner */
        .canteen-hero {
            background: linear-gradient(125deg, #064e3b 0%, #0f766e 60%, #14b8a6 100%);
            color: #ffffff;
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.15rem;
            box-shadow: 0 6px 20px rgba(6, 78, 59, 0.14);
        }
        .canteen-hero-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .canteen-hero h1 {
            margin: 0;
            font-size: 1.7rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: -0.02em;
        }
        .canteen-hero p {
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #d1fae5;
        }
        .hero-pill {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #ffffff;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }

        /* Elevated KPI Cards */
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #0f766e;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .kpi-card.amber {
            border-left-color: #d97706;
        }
        .kpi-card.rose {
            border-left-color: #e11d48;
        }
        .kpi-card.slate {
            border-left-color: #334155;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.25rem;
        }

        /* Meal slot cards */
        .slot-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .slot-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0f766e;
            margin-bottom: 0.35rem;
        }
        .slot-meta {
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.5;
        }

        /* Policy highlight card */
        .policy-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .policy-card.winner {
            background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 42%);
            border: 1.5px solid #0f766e;
        }

        /* Clean native widgets */
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.8rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        .safety-banner {
            background: #f0fdfa;
            border: 1px solid #99f6e4;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            color: #115e59;
            font-size: 0.87rem;
            margin-bottom: 1.1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(title: str, subtitle: str, badge_text: str) -> None:
    """Render a consistent modern page header and food-safety guardrail note."""
    st.markdown(
        f"""
        <div class="canteen-hero">
            <div class="canteen-hero-top">
                <div>
                    <h1>{title}</h1>
                    <p>{subtitle}</p>
                </div>
                <span class="hero-pill">{badge_text}</span>
            </div>
        </div>
        <div class="safety-banner">
            <strong>Kitchen Guardrail Policy:</strong> Recommendations enforce shelf-life slots and batch safety limits.
            No automated microbiological food-safety judgments are performed.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str, accent: str = "") -> None:
    """Render a styled KPI summary card."""
    cls = f"kpi-card {accent}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
