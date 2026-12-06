"""Custom CSS theme and UI badge/card helpers for MediFlow AI."""

from __future__ import annotations

import html
import streamlit as st

from mediflow.config import PALETTE


def apply_custom_theme() -> None:
    """Apply the white, dark navy, and blue healthcare technology palette."""
    st.markdown(
        f"""
        <style>
        /* Main app background */
        .stApp {{
            background-color: {PALETTE['bg_canvas']};
            color: {PALETTE['text_primary']};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE['navy_dark']};
            color: {PALETTE['white']};
            border-right: 1px solid #1E3A5F;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}
        section[data-testid="stSidebar"] .stRadio > div > label {{
            padding: 0.45rem 0.75rem;
            border-radius: 8px;
            margin-bottom: 0.2rem;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] .stRadio > div > label:hover {{
            background-color: rgba(37, 99, 235, 0.22);
        }}
        section[data-testid="stSidebar"] input {{
            color: {PALETTE['text_primary']} !important;
            background-color: {PALETTE['white']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            background-color: {PALETTE['blue_primary']};
            color: {PALETTE['white']};
            border: 1px solid #3B82F6;
            border-radius: 8px;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background-color: {PALETTE['blue_bright']};
            border-color: #60A5FA;
        }}

        /* Top hero header */
        .mf-header {{
            background: linear-gradient(135deg, {PALETTE['navy_dark']} 0%, {PALETTE['navy']} 55%, {PALETTE['blue_primary']} 100%);
            color: {PALETTE['white']};
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(11, 31, 58, 0.12);
        }}
        .mf-header h1 {{
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE['white']};
            letter-spacing: -0.02em;
        }}
        .mf-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #DBEAFE;
        }}

        /* KPI cards */
        .mf-kpi-card {{
            background-color: {PALETTE['white']};
            border: 1px solid {PALETTE['border']};
            border-top: 4px solid {PALETTE['blue_primary']};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            height: 100%;
        }}
        .mf-kpi-card.critical {{
            border-top-color: {PALETTE['risk_critical']};
        }}
        .mf-kpi-card.warning {{
            border-top-color: {PALETTE['risk_high']};
        }}
        .mf-kpi-card.navy {{
            border-top-color: {PALETTE['navy_dark']};
        }}
        .mf-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETTE['text_secondary']};
            margin-bottom: 0.35rem;
        }}
        .mf-kpi-value {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {PALETTE['navy_dark']};
            line-height: 1.15;
        }}
        .mf-kpi-sub {{
            font-size: 0.8rem;
            color: {PALETTE['text_secondary']};
            margin-top: 0.3rem;
        }}

        /* Section cards */
        .mf-card {{
            background-color: {PALETTE['white']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }}
        .mf-card h3 {{
            margin-top: 0;
            color: {PALETTE['navy_dark']};
            font-size: 1.05rem;
            font-weight: 700;
        }}

        /* Notice banners */
        .mf-notice {{
            background-color: {PALETTE['blue_tint']};
            border-left: 4px solid {PALETTE['blue_primary']};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: {PALETTE['navy']};
            margin-bottom: 1rem;
        }}
        .mf-warning-banner {{
            background-color: #FEF3C7;
            border-left: 4px solid #D97706;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            font-size: 0.88rem;
            color: #78350F;
            margin-bottom: 1rem;
        }}

        /* Risk pills */
        .mf-badge {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }}
        .mf-badge-critical {{ background-color: #FEE2E2; color: #991B1B; }}
        .mf-badge-high {{ background-color: #FFEDD5; color: #9A3412; }}
        .mf-badge-medium {{ background-color: #FEF3C7; color: #92400E; }}
        .mf-badge-low {{ background-color: #DCFCE7; color: #166534; }}
        .mf-badge-blue {{ background-color: #DBEAFE; color: #1E40AF; }}

        /* Buttons in main area */
        .stButton > button[kind="primary"] {{
            background-color: {PALETTE['blue_primary']};
            border-color: {PALETTE['blue_primary']};
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {PALETTE['navy']};
            border-color: {PALETTE['navy']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent navy-to-blue header banner for each module."""
    st.markdown(
        f"""
        <div class="mf-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    variant: str = "default",
) -> None:
    """Render a styled KPI metric card."""
    cls = "mf-kpi-card"
    if variant in {"critical", "warning", "navy"}:
        cls += f" {variant}"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="mf-kpi-label">{html.escape(label)}</div>
            <div class="mf-kpi-value">{html.escape(value)}</div>
            <div class="mf-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(level: str) -> str:
    """Return an HTML pill badge for a risk level."""
    norm = (level or "").strip().lower()
    if norm in {"critical", "expired"}:
        cls = "mf-badge-critical"
    elif norm == "high":
        cls = "mf-badge-high"
    elif norm in {"medium", "watch"}:
        cls = "mf-badge-medium"
    elif norm in {"low", "safe", "not required", "approved"}:
        cls = "mf-badge-low"
    else:
        cls = "mf-badge-blue"
    return f'<span class="mf-badge {cls}">{html.escape(level)}</span>'
