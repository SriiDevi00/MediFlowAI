"""Interactive Plotly charts and table formatting helpers for MediFlow AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from mediflow.config import PALETTE

RISK_COLOR_MAP = {
    "Critical": PALETTE["risk_critical"],
    "Expired": PALETTE["risk_critical"],
    "High": PALETTE["risk_high"],
    "Medium": PALETTE["risk_medium"],
    "Watch": PALETTE["risk_medium"],
    "Low": PALETTE["blue_bright"],
    "Safe": PALETTE["risk_safe"],
}


def chart_risk_distribution(stockout_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of stockout risk counts across healthcare facilities."""
    if stockout_df.empty:
        return go.Figure()

    grouped = (
        stockout_df.groupby(["facility_name", "risk_level"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    fig = px.bar(
        grouped,
        x="facility_name",
        y="count",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": ["Critical", "High", "Medium", "Low"]},
        title="Stockout Risk Profile by Healthcare Facility",
        labels={"facility_name": "Facility", "count": "Tracked Medicines", "risk_level": "Risk Level"},
    )
    fig.update_layout(
        plot_bgcolor=PALETTE["white"],
        paper_bgcolor=PALETTE["white"],
        font=dict(color=PALETTE["navy_dark"]),
        barmode="stack",
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_tickangle=-18,
        legend_title_text="Risk",
    )
    return fig


def chart_days_to_stockout(stockout_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of the most urgent medicines by days of stock remaining."""
    if stockout_df.empty:
        return go.Figure()

    top = stockout_df.sort_values("days_until_stockout").head(12).copy()
    top["label"] = top["medicine_name"] + " — " + top["facility_name"]
    top = top.iloc[::-1]

    fig = px.bar(
        top,
        x="days_until_stockout",
        y="label",
        color="risk_level",
        orientation="h",
        color_discrete_map=RISK_COLOR_MAP,
        title="Lowest Days-of-Cover Medicines (Urgency Ranking)",
        labels={"days_until_stockout": "Estimated Days Until Stockout", "label": ""},
    )
    fig.add_vline(x=5, line_dash="dash", line_color=PALETTE["risk_critical"], annotation_text="5d Critical")
    fig.add_vline(x=10, line_dash="dot", line_color=PALETTE["risk_high"], annotation_text="10d High")
    fig.update_layout(
        plot_bgcolor=PALETTE["white"],
        paper_bgcolor=PALETTE["white"],
        font=dict(color=PALETTE["navy_dark"]),
        margin=dict(l=20, r=20, t=50, b=20),
        height=430,
        legend_title_text="Risk Level",
    )
    return fig


def chart_expiry_wastage(expiry_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing projected expiry wastage value by facility and risk tier."""
    if expiry_df.empty:
        return go.Figure()

    at_risk = expiry_df[expiry_df["projected_wastage_units"] > 0].copy()
    if at_risk.empty:
        fig = go.Figure()
        fig.update_layout(
            title="Projected Medicine Wastage Value ($)",
            plot_bgcolor=PALETTE["white"],
            paper_bgcolor=PALETTE["white"],
        )
        return fig

    grouped = (
        at_risk.groupby(["facility_name", "expiry_risk"], as_index=False)["estimated_wastage_value"]
        .sum()
    )
    fig = px.bar(
        grouped,
        x="facility_name",
        y="estimated_wastage_value",
        color="expiry_risk",
        color_discrete_map=RISK_COLOR_MAP,
        title="Potential Medicine Wastage Exposure by Facility ($)",
        labels={
            "facility_name": "Facility",
            "estimated_wastage_value": "At-Risk Value ($)",
            "expiry_risk": "Expiry Risk",
        },
    )
    fig.update_layout(
        plot_bgcolor=PALETTE["white"],
        paper_bgcolor=PALETTE["white"],
        font=dict(color=PALETTE["navy_dark"]),
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_tickangle=-18,
    )
    return fig


def chart_consumption_trend(
    history_df: pd.DataFrame,
    facility_name: str,
    medicine_name: str,
    forecast_daily_demand: float,
) -> go.Figure:
    """Line chart of 30-day consumption history with scikit-learn projected demand line."""
    sub = history_df[
        (history_df["facility_name"] == facility_name)
        & (history_df["medicine_name"] == medicine_name)
    ].sort_values("record_date")

    fig = go.Figure()
    if not sub.empty:
        fig.add_trace(
            go.Scatter(
                x=sub["record_date"],
                y=sub["units_consumed"],
                mode="lines+markers",
                name="Historical Daily Consumption",
                line=dict(color=PALETTE["blue_primary"], width=2.5),
                marker=dict(size=5, color=PALETTE["navy_dark"]),
            )
        )
        fig.add_hline(
            y=forecast_daily_demand,
            line_dash="dash",
            line_color=PALETTE["risk_high"],
            annotation_text=f"Projected Demand: {forecast_daily_demand:.1f}/day",
        )
    fig.update_layout(
        title=f"30-Day Consumption Trend — {medicine_name} ({facility_name})",
        xaxis_title="Date",
        yaxis_title="Units Consumed",
        plot_bgcolor=PALETTE["white"],
        paper_bgcolor=PALETTE["white"],
        font=dict(color=PALETTE["navy_dark"]),
        margin=dict(l=20, r=20, t=50, b=20),
        height=340,
    )
    return fig


def chart_procurement_spend(procurement_df: pd.DataFrame) -> go.Figure:
    """Bar chart of recommended procurement spend by medicine."""
    active = procurement_df[procurement_df["recommended_order_qty"] > 0].copy()
    if active.empty:
        fig = go.Figure()
        fig.update_layout(
            title="Recommended Procurement Spend by Medicine ($)",
            plot_bgcolor=PALETTE["white"],
            paper_bgcolor=PALETTE["white"],
        )
        return fig

    grouped = (
        active.groupby(["medicine_name", "urgency"], as_index=False)["estimated_order_cost"]
        .sum()
        .sort_values("estimated_order_cost", ascending=True)
    )
    fig = px.bar(
        grouped,
        x="estimated_order_cost",
        y="medicine_name",
        color="urgency",
        orientation="h",
        color_discrete_map=RISK_COLOR_MAP,
        title="Recommended Procurement Investment by Medicine ($)",
        labels={
            "estimated_order_cost": "Estimated Order Cost ($)",
            "medicine_name": "",
            "urgency": "Urgency",
        },
    )
    fig.update_layout(
        plot_bgcolor=PALETTE["white"],
        paper_bgcolor=PALETTE["white"],
        font=dict(color=PALETTE["navy_dark"]),
        margin=dict(l=20, r=20, t=50, b=20),
        height=380,
    )
    return fig
