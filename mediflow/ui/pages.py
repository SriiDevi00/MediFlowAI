"""Module views (A through H) for the MediFlow AI Streamlit application."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from mediflow.ai.decision_engine import DecisionIntelligenceEngine
from mediflow.config import SIMULATION_DISCLAIMER
from mediflow.database import DatabaseManager
from mediflow.ui.components import (
    chart_consumption_trend,
    chart_days_to_stockout,
    chart_expiry_wastage,
    chart_procurement_spend,
    chart_risk_distribution,
)
from mediflow.ui.styles import render_kpi_card, render_page_header, risk_badge_html
from mediflow.validation import parse_iso_date, validate_inventory_input


def render_page(
    page_name: str,
    db: DatabaseManager,
    inventory_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    history_df: pd.DataFrame,
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    redistribution_proposals: list[dict],
    excluded_batches: list[dict],
    procurement_df: pd.DataFrame,
    ai_engine: DecisionIntelligenceEngine,
) -> None:
    """Route to the selected MediFlow AI module."""
    if page_name == "Overview Dashboard":
        _render_overview(facilities_df, inventory_df, stockout_df, expiry_df, redistribution_proposals, procurement_df)
    elif page_name == "Inventory Management":
        _render_inventory_management(db, inventory_df, facilities_df)
    elif page_name == "Predictive Stockout Intelligence":
        _render_stockout_intelligence(stockout_df, history_df)
    elif page_name == "Medicine Expiry Intelligence":
        _render_expiry_intelligence(expiry_df)
    elif page_name == "Smart Resource Redistribution":
        _render_redistribution(redistribution_proposals, excluded_batches)
    elif page_name == "Intelligent Procurement Planning":
        _render_procurement_planning(procurement_df)
    elif page_name == "AI Decision Intelligence":
        _render_ai_decision_intelligence(
            ai_engine, stockout_df, expiry_df, redistribution_proposals, procurement_df
        )
    elif page_name == "Approval Centre":
        _render_approval_centre(db)


# ---------------------------------------------------------------------------
# A. Overview Dashboard
# ---------------------------------------------------------------------------
def _render_overview(
    facilities_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    redistribution_proposals: list[dict],
    procurement_df: pd.DataFrame,
) -> None:
    render_page_header(
        "MediFlow AI — Supply Intelligence Overview",
        "Real-time visibility across healthcare facilities, shortage risk, expiry exposure, and recommended actions.",
    )

    total_facilities = int(facilities_df["name"].nunique()) if not facilities_df.empty else 0
    total_medicines = int(inventory_df["medicine_name"].nunique()) if not inventory_df.empty else 0
    low_stock_count = (
        int((stockout_df["usable_qty"] < stockout_df["min_stock"]).sum())
        if not stockout_df.empty
        else 0
    )
    predicted_stockouts = (
        int(stockout_df["risk_level"].isin(["Critical", "High"]).sum())
        if not stockout_df.empty
        else 0
    )
    expiry_risk_count = (
        int(expiry_df["expiry_risk"].isin(["Expired", "Critical", "High"]).sum())
        if not expiry_df.empty
        else 0
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Healthcare Facilities", f"{total_facilities}", "Active regional nodes", "navy")
    with c2:
        render_kpi_card("Medicines Tracked", f"{total_medicines}", f"{len(inventory_df)} active batches", "default")
    with c3:
        render_kpi_card("Low-Stock Alerts", f"{low_stock_count}", "Below minimum stock", "warning")
    with c4:
        render_kpi_card("Predicted Stockouts", f"{predicted_stockouts}", "Critical / High risk", "critical")
    with c5:
        wastage_val = float(expiry_df["estimated_wastage_value"].sum()) if not expiry_df.empty else 0.0
        render_kpi_card("Expiry Risk Batches", f"{expiry_risk_count}", f"${wastage_val:,.0f} at wastage risk", "warning")

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(chart_risk_distribution(stockout_df), use_container_width=True)
    with col_right:
        st.plotly_chart(chart_expiry_wastage(expiry_df), use_container_width=True)

    st.subheader("Facility-Level Supply Health Summary")
    if stockout_df.empty:
        st.info("No inventory data available.")
        return

    fac_summary = (
        stockout_df.groupby("facility_name", as_index=False)
        .agg(
            tracked_medicines=("medicine_name", "count"),
            total_usable_units=("usable_qty", "sum"),
            critical_alerts=("risk_level", lambda s: int((s == "Critical").sum())),
            high_alerts=("risk_level", lambda s: int((s == "High").sum())),
            min_days_cover=("days_until_stockout", "min"),
        )
    )
    exp_summary = (
        expiry_df.groupby("facility_name", as_index=False)
        .agg(
            expiry_risk_batches=("expiry_risk", lambda s: int(s.isin(["Expired", "Critical", "High"]).sum())),
            wastage_exposure_usd=("estimated_wastage_value", "sum"),
        )
        if not expiry_df.empty
        else pd.DataFrame(columns=["facility_name", "expiry_risk_batches", "wastage_exposure_usd"])
    )
    merged = fac_summary.merge(exp_summary, on="facility_name", how="left").fillna(0)
    merged["expiry_risk_batches"] = merged["expiry_risk_batches"].astype(int)
    merged["wastage_exposure_usd"] = merged["wastage_exposure_usd"].map(lambda v: f"${v:,.2f}")
    merged = merged.rename(
        columns={
            "facility_name": "Facility",
            "tracked_medicines": "Medicines",
            "total_usable_units": "Usable Units",
            "critical_alerts": "Critical Risk",
            "high_alerts": "High Risk",
            "min_days_cover": "Lowest Cover (Days)",
            "expiry_risk_batches": "Expiry Risk Batches",
            "wastage_exposure_usd": "Wastage Exposure",
        }
    )
    st.dataframe(merged, use_container_width=True, hide_index=True)

    active_orders = (
        int((procurement_df["recommended_order_qty"] > 0).sum())
        if not procurement_df.empty
        else 0
    )
    st.markdown(
        f"""
        <div class="mf-notice">
            <strong>Action Snapshot:</strong> {len(redistribution_proposals)} safe redistribution proposal(s)
            and {active_orders} procurement recommendation(s) are queued in the <strong>Approval Centre</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# B. Inventory Management
# ---------------------------------------------------------------------------
def _render_inventory_management(
    db: DatabaseManager,
    inventory_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
) -> None:
    render_page_header(
        "Inventory Management",
        "Inspect multi-facility medicine batches, stock thresholds, and add or update inventory records.",
    )

    f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
    facility_options = ["All Facilities"] + sorted(inventory_df["facility_name"].unique().tolist())
    category_options = ["All Categories"] + sorted(inventory_df["category"].unique().tolist())
    with f_col1:
        sel_fac = st.selectbox("Filter by Facility", facility_options)
    with f_col2:
        sel_cat = st.selectbox("Filter by Category", category_options)
    with f_col3:
        search_q = st.text_input("Search Medicine or Batch", placeholder="e.g. Insulin or INS-2409A")

    view_df = inventory_df.copy()
    if sel_fac != "All Facilities":
        view_df = view_df[view_df["facility_name"] == sel_fac]
    if sel_cat != "All Categories":
        view_df = view_df[view_df["category"] == sel_cat]
    if search_q.strip():
        q = search_q.strip().lower()
        view_df = view_df[
            view_df["medicine_name"].str.lower().str.contains(q, na=False)
            | view_df["batch_number"].str.lower().str.contains(q, na=False)
        ]

    today = date.today()
    view_df["Status"] = view_df.apply(
        lambda r: (
            "Expired"
            if (parse_iso_date(r["expiry_date"]) or today) <= today
            else ("Low Stock" if r["available_qty"] < r["min_stock"] else "Healthy")
        ),
        axis=1,
    )

    display_df = view_df[
        [
            "id",
            "medicine_name",
            "facility_name",
            "category",
            "batch_number",
            "available_qty",
            "unit",
            "daily_consumption",
            "min_stock",
            "safety_stock",
            "expiry_date",
            "Status",
        ]
    ].rename(
        columns={
            "id": "ID",
            "medicine_name": "Medicine Name",
            "facility_name": "Facility",
            "category": "Category",
            "batch_number": "Batch Number",
            "available_qty": "Available Qty",
            "unit": "Unit",
            "daily_consumption": "Daily Consumption",
            "min_stock": "Min Stock",
            "safety_stock": "Safety Stock",
            "expiry_date": "Expiry Date",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    tab_add, tab_edit = st.tabs(["Add New Inventory Batch", "Edit / Update Existing Batch"])

    known_facilities = sorted(facilities_df["name"].unique().tolist()) if not facilities_df.empty else []
    known_categories = sorted(
        set(inventory_df["category"].tolist())
        | {"Antibiotic", "Endocrine", "Analgesic", "Respiratory", "Emergency", "Maternal Health", "IV Fluids", "Cardiovascular", "Gastrointestinal"}
    )

    with tab_add:
        with st.form("add_inventory_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                fac_choice = st.selectbox("Healthcare Facility", known_facilities + ["+ Custom Facility"])
                custom_fac = st.text_input("Custom Facility Name (if selected above)", placeholder="Optional")
                med_name = st.text_input("Medicine Name", placeholder="e.g. Amoxicillin 500mg Capsules")
                category = st.selectbox("Therapeutic Category", known_categories)
            with c2:
                batch_no = st.text_input("Batch Number", placeholder="e.g. AMX-2601A")
                unit = st.text_input("Unit", value="Units", placeholder="Tablets / Vials / Pens")
                avail_qty = st.number_input("Available Quantity", min_value=0, value=250, step=10)
                daily_cons = st.number_input("Daily Consumption", min_value=0.0, value=15.0, step=1.0)
            with c3:
                min_stock = st.number_input("Minimum Stock", min_value=0, value=100, step=10)
                safety_stock = st.number_input("Safety Stock", min_value=0, value=50, step=10)
                unit_cost = st.number_input("Unit Cost ($)", min_value=0.0, value=1.50, step=0.10)
                lead_time = st.number_input("Supplier Lead Time (Days)", min_value=1, max_value=90, value=5, step=1)
                expiry_dt = st.date_input("Expiry Date", value=today + timedelta(days=120))

            submitted_add = st.form_submit_button("Add Batch to Inventory", type="primary")
            if submitted_add:
                final_fac = custom_fac.strip() if fac_choice == "+ Custom Facility" else fac_choice
                val = validate_inventory_input(
                    facility_name=final_fac,
                    medicine_name=med_name,
                    category=category,
                    unit=unit,
                    batch_number=batch_no,
                    available_qty=avail_qty,
                    daily_consumption=daily_cons,
                    min_stock=min_stock,
                    safety_stock=safety_stock,
                    unit_cost=unit_cost,
                    supplier_lead_time_days=lead_time,
                    expiry_date=expiry_dt,
                )
                if not val.is_valid:
                    for err in val.errors:
                        st.error(err)
                else:
                    try:
                        db.add_inventory_record(val.cleaned_data)
                        st.success(
                            f"Added batch {val.cleaned_data['batch_number']} ({val.cleaned_data['medicine_name']}) "
                            f"at {val.cleaned_data['facility_name']}."
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    with tab_edit:
        if inventory_df.empty:
            st.info("No records available to edit.")
            return

        record_labels = {
            f"#{row['id']} — {row['medicine_name']} | {row['facility_name']} (Batch {row['batch_number']})": int(row["id"])
            for _, row in inventory_df.iterrows()
        }
        selected_label = st.selectbox("Select Batch to Edit", list(record_labels.keys()))
        selected_id = record_labels[selected_label]
        rec = inventory_df[inventory_df["id"] == selected_id].iloc[0]

        with st.form("edit_inventory_form"):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                e_fac = st.text_input("Facility", value=str(rec["facility_name"]))
                e_med = st.text_input("Medicine Name", value=str(rec["medicine_name"]))
                e_cat = st.text_input("Category", value=str(rec["category"]))
                e_unit = st.text_input("Unit", value=str(rec["unit"]))
            with ec2:
                e_batch = st.text_input("Batch Number", value=str(rec["batch_number"]))
                e_qty = st.number_input("Available Quantity", min_value=0, value=int(rec["available_qty"]), step=10)
                e_cons = st.number_input("Daily Consumption", min_value=0.0, value=float(rec["daily_consumption"]), step=1.0)
                e_min = st.number_input("Minimum Stock", min_value=0, value=int(rec["min_stock"]), step=10)
            with ec3:
                e_safety = st.number_input("Safety Stock", min_value=0, value=int(rec["safety_stock"]), step=10)
                e_cost = st.number_input("Unit Cost ($)", min_value=0.0, value=float(rec["unit_cost"]), step=0.05)
                e_lead = st.number_input(
                    "Supplier Lead Time (Days)",
                    min_value=1,
                    max_value=90,
                    value=int(rec["supplier_lead_time_days"]),
                    step=1,
                )
                parsed_exp = parse_iso_date(str(rec["expiry_date"])) or (today + timedelta(days=90))
                e_exp = st.date_input("Expiry Date", value=parsed_exp)

            submitted_edit = st.form_submit_button("Save Batch Updates", type="primary")
            if submitted_edit:
                val = validate_inventory_input(
                    facility_name=e_fac,
                    medicine_name=e_med,
                    category=e_cat,
                    unit=e_unit,
                    batch_number=e_batch,
                    available_qty=e_qty,
                    daily_consumption=e_cons,
                    min_stock=e_min,
                    safety_stock=e_safety,
                    unit_cost=e_cost,
                    supplier_lead_time_days=e_lead,
                    expiry_date=e_exp,
                )
                if not val.is_valid:
                    for err in val.errors:
                        st.error(err)
                else:
                    try:
                        db.update_inventory_record(selected_id, val.cleaned_data)
                        st.success(f"Updated record #{selected_id} ({val.cleaned_data['batch_number']}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not update record: {exc}")


# ---------------------------------------------------------------------------
# C. Predictive Stockout Intelligence
# ---------------------------------------------------------------------------
def _render_stockout_intelligence(
    stockout_df: pd.DataFrame,
    history_df: pd.DataFrame,
) -> None:
    render_page_header(
        "Predictive Stockout Intelligence",
        "Forecast days until stockout, predicted depletion dates, and transparent risk explanations.",
    )

    if stockout_df.empty:
        st.info("No stockout data available.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Critical Stockout Risk", f"{int((stockout_df['risk_level'] == 'Critical').sum())}", "<= 5 days cover", "critical")
    with c2:
        render_kpi_card("High Stockout Risk", f"{int((stockout_df['risk_level'] == 'High').sum())}", "<= 10 days or below min", "warning")
    with c3:
        render_kpi_card("Medium Watchlist", f"{int((stockout_df['risk_level'] == 'Medium').sum())}", "<= 21 days cover", "default")
    with c4:
        render_kpi_card("Healthy Buffer", f"{int((stockout_df['risk_level'] == 'Low').sum())}", "> 21 days cover", "navy")

    st.markdown("<br>", unsafe_allow_html=True)

    fc1, fc2 = st.columns(2)
    with fc1:
        risk_filter = st.multiselect(
            "Filter Risk Levels",
            ["Critical", "High", "Medium", "Low"],
            default=["Critical", "High", "Medium", "Low"],
        )
    with fc2:
        fac_filter = st.selectbox(
            "Filter Facility",
            ["All Facilities"] + sorted(stockout_df["facility_name"].unique().tolist()),
        )

    filtered = stockout_df[stockout_df["risk_level"].isin(risk_filter)]
    if fac_filter != "All Facilities":
        filtered = filtered[filtered["facility_name"] == fac_filter]

    st.plotly_chart(chart_days_to_stockout(filtered), use_container_width=True)

    st.subheader("Stockout Risk Matrix & Root-Cause Explanations")
    show_df = filtered[
        [
            "risk_level",
            "medicine_name",
            "facility_name",
            "usable_qty",
            "unit",
            "forecast_daily_demand",
            "demand_trend_pct",
            "days_until_stockout",
            "predicted_stockout_date",
            "risk_reason",
        ]
    ].rename(
        columns={
            "risk_level": "Risk",
            "medicine_name": "Medicine",
            "facility_name": "Facility",
            "usable_qty": "Usable Stock",
            "unit": "Unit",
            "forecast_daily_demand": "Forecast Daily Demand",
            "demand_trend_pct": "30d Trend (%)",
            "days_until_stockout": "Days Left",
            "predicted_stockout_date": "Predicted Stockout Date",
            "risk_reason": "Why at Risk",
        }
    )
    st.dataframe(show_df, use_container_width=True, hide_index=True)

    st.subheader("Consumption Forecast Drill-Down (Scikit-Learn Demand Trend)")
    if not filtered.empty:
        item_options = {
            f"{r['medicine_name']} — {r['facility_name']} ({r['risk_level']})": r
            for _, r in filtered.iterrows()
        }
        sel_item = st.selectbox("Select Medicine & Facility to Inspect Trend", list(item_options.keys()))
        row = item_options[sel_item]
        st.plotly_chart(
            chart_consumption_trend(
                history_df,
                row["facility_name"],
                row["medicine_name"],
                float(row["forecast_daily_demand"]),
            ),
            use_container_width=True,
        )
        st.markdown(
            f"""
            <div class="mf-card">
                <h3>Risk Assessment {risk_badge_html(row['risk_level'])}</h3>
                <p><strong>Forecast Method:</strong> {row['forecast_method']} &nbsp;|&nbsp;
                <strong>Predicted Stockout Date:</strong> {row['predicted_stockout_date']} &nbsp;|&nbsp;
                <strong>Supplier Lead Time:</strong> {int(row['supplier_lead_time_days'])} days</p>
                <p>{row['risk_reason']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# D. Medicine Expiry Intelligence
# ---------------------------------------------------------------------------
def _render_expiry_intelligence(expiry_df: pd.DataFrame) -> None:
    render_page_header(
        "Medicine Expiry Intelligence",
        "FEFO batch-level analysis estimating local consumption before expiry and preventing avoidable wastage.",
    )

    if expiry_df.empty:
        st.info("No batch expiry records found.")
        return

    expired_cnt = int((expiry_df["expiry_risk"] == "Expired").sum())
    crit_cnt = int((expiry_df["expiry_risk"] == "Critical").sum())
    high_cnt = int((expiry_df["expiry_risk"] == "High").sum())
    wastage_units = int(expiry_df["projected_wastage_units"].sum())
    wastage_value = float(expiry_df["estimated_wastage_value"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Expired / Critical", f"{expired_cnt + crit_cnt}", f"{expired_cnt} expired, {crit_cnt} <=30d", "critical")
    with c2:
        render_kpi_card("High Expiry Risk", f"{high_cnt}", "31–60d with surplus", "warning")
    with c3:
        render_kpi_card("Units at Wastage Risk", f"{wastage_units:,}", "Unlikely to be used locally", "default")
    with c4:
        render_kpi_card("Potential Wastage ($)", f"${wastage_value:,.2f}", "Preventable via transfer/FEFO", "navy")

    st.markdown("<br>", unsafe_allow_html=True)

    selected_tiers = st.multiselect(
        "Filter Expiry Risk Tiers",
        ["Expired", "Critical", "High", "Watch", "Safe"],
        default=["Expired", "Critical", "High", "Watch"],
    )
    filtered = expiry_df[expiry_df["expiry_risk"].isin(selected_tiers)]

    st.plotly_chart(chart_expiry_wastage(filtered if not filtered.empty else expiry_df), use_container_width=True)

    st.subheader("Batch Expiry & FEFO Consumability Table")
    table_df = filtered[
        [
            "expiry_risk",
            "medicine_name",
            "facility_name",
            "batch_number",
            "available_qty",
            "unit",
            "expiry_date",
            "days_to_expiry",
            "can_consume_before_expiry",
            "projected_wastage_units",
            "estimated_wastage_value",
            "recommended_action",
        ]
    ].rename(
        columns={
            "expiry_risk": "Expiry Risk",
            "medicine_name": "Medicine",
            "facility_name": "Facility",
            "batch_number": "Batch",
            "available_qty": "Batch Qty",
            "unit": "Unit",
            "expiry_date": "Expiry Date",
            "days_to_expiry": "Days Left",
            "can_consume_before_expiry": "Consumable Locally?",
            "projected_wastage_units": "Wastage Units",
            "estimated_wastage_value": "Wastage Value ($)",
            "recommended_action": "Recommended Action",
        }
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# E. Smart Resource Redistribution
# ---------------------------------------------------------------------------
def _render_redistribution(
    proposals: list[dict],
    excluded_batches: list[dict],
) -> None:
    render_page_header(
        "Smart Resource Redistribution",
        "Matches surplus near-expiry batches to shortage facilities while enforcing safety stock, lead time, and expiry rules.",
    )

    st.markdown(
        """
        <div class="mf-notice">
            <strong>Deterministic Safety Guardrails:</strong> Transfers never use expired stock, require
            &gt; 7 days remaining shelf life after transit, preserve the sending facility's full
            <em>Minimum + Safety Stock</em> floor, and are capped to destination consumption capacity.
            All proposals require human sign-off in the <strong>Approval Centre</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_units = sum(p["quantity"] for p in proposals)
    total_saved = sum(p["wastage_saved_value"] for p in proposals)
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Transfer Proposals", f"{len(proposals)}", "Safe matches identified", "default")
    with c2:
        render_kpi_card("Units Reallocated", f"{total_units:,}", "To shortage facilities", "navy")
    with c3:
        render_kpi_card("Wastage Prevented ($)", f"${total_saved:,.2f}", "Value saved from expiry", "warning")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Recommended Inter-Facility Transfer Proposals")
    if not proposals:
        st.info("No safe surplus-to-shortage transfers are currently required or eligible.")
    else:
        prop_df = pd.DataFrame(proposals)[
            [
                "urgency",
                "medicine_name",
                "source_facility",
                "destination_facility",
                "batch_number",
                "quantity",
                "unit",
                "transport_lead_time_days",
                "days_to_expiry",
                "source_remaining_stock",
                "source_reserve_floor",
                "dest_post_transfer_days",
                "wastage_saved_value",
                "rationale",
            ]
        ].rename(
            columns={
                "urgency": "Urgency",
                "medicine_name": "Medicine",
                "source_facility": "Source Facility",
                "destination_facility": "Destination Facility",
                "batch_number": "Batch",
                "quantity": "Transfer Qty",
                "unit": "Unit",
                "transport_lead_time_days": "Transit (Days)",
                "days_to_expiry": "Batch Life (Days)",
                "source_remaining_stock": "Source Remaining",
                "source_reserve_floor": "Source Safety Floor",
                "dest_post_transfer_days": "Dest Cover After (Days)",
                "wastage_saved_value": "Wastage Saved ($)",
                "rationale": "Safety & Demand Rationale",
            }
        )
        st.dataframe(prop_df, use_container_width=True, hide_index=True)

    st.subheader("Safety Exclusion Audit (Blocked Batches)")
    if excluded_batches:
        excl_df = pd.DataFrame(excluded_batches).rename(
            columns={
                "facility_name": "Facility",
                "medicine_name": "Medicine",
                "batch_number": "Batch",
                "quantity": "Blocked Qty",
                "reason": "Safety Exclusion Reason",
            }
        )
        st.dataframe(excl_df, use_container_width=True, hide_index=True)
    else:
        st.success("No batches violated transfer shelf-life guardrails.")


# ---------------------------------------------------------------------------
# F. Intelligent Procurement Planning
# ---------------------------------------------------------------------------
def _render_procurement_planning(procurement_df: pd.DataFrame) -> None:
    render_page_header(
        "Intelligent Procurement Planning",
        "Demand-driven reorder points, supplier lead-time protection, and recommended purchase quantities.",
    )

    if procurement_df.empty:
        st.info("No procurement records available.")
        return

    active = procurement_df[procurement_df["recommended_order_qty"] > 0]
    total_spend = float(active["estimated_order_cost"].sum())
    total_inbound = int(procurement_df["inbound_redistribution_qty"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Reorder Actions Needed", f"{len(active)}", "Within 14-day horizon", "warning")
    with c2:
        render_kpi_card("Urgent / Critical POs", f"{int(active['urgency'].isin(['Critical', 'High']).sum())}", "Immediate reorder suggested", "critical")
    with c3:
        render_kpi_card("Estimated Order Spend", f"${total_spend:,.2f}", "For 30d target coverage", "navy")
    with c4:
        render_kpi_card("Transfer Offset Units", f"{total_inbound:,}", "Demand met via redistribution", "default")

    st.markdown("<br>", unsafe_allow_html=True)
    st.plotly_chart(chart_procurement_spend(procurement_df), use_container_width=True)

    show_only_orders = st.checkbox("Show only items requiring a purchase order", value=True)
    view_df = active if show_only_orders else procurement_df

    st.subheader("Procurement Schedule & Reorder Recommendations")
    disp = view_df[
        [
            "urgency",
            "medicine_name",
            "facility_name",
            "usable_qty",
            "inbound_redistribution_qty",
            "effective_stock_after_transfer",
            "reorder_point",
            "recommended_order_qty",
            "unit",
            "suggested_reorder_date",
            "estimated_order_cost",
            "procurement_rationale",
        ]
    ].rename(
        columns={
            "urgency": "Urgency",
            "medicine_name": "Medicine",
            "facility_name": "Facility",
            "usable_qty": "Current Usable",
            "inbound_redistribution_qty": "Planned Transfer In",
            "effective_stock_after_transfer": "Effective Stock",
            "reorder_point": "Reorder Point",
            "recommended_order_qty": "Order Qty",
            "unit": "Unit",
            "suggested_reorder_date": "Suggested Reorder Date",
            "estimated_order_cost": "Est. Cost ($)",
            "procurement_rationale": "Calculation Basis",
        }
    )
    st.dataframe(disp, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# G. AI Decision Intelligence
# ---------------------------------------------------------------------------
def _render_ai_decision_intelligence(
    ai_engine: DecisionIntelligenceEngine,
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    redistribution_proposals: list[dict],
    procurement_df: pd.DataFrame,
) -> None:
    render_page_header(
        "AI Decision Intelligence",
        "Plain-language operational briefings and Q&A grounded strictly in deterministic safety calculations.",
    )

    briefing = ai_engine.generate_briefing(
        stockout_df, expiry_df, redistribution_proposals, procurement_df
    )
    badge = risk_badge_html("Gemini Active" if briefing.used_gemini else "Deterministic Mode")
    st.markdown(
        f"""
        <div class="mf-notice">
            {badge} &nbsp;<strong>{briefing.mode_label}</strong><br/>
            AI explanations translate verified supply-chain numbers into plain language and
            <strong>never override</strong> deterministic safety stock, expiry, or reorder rules.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="mf-card"><h3>Executive Network Summary</h3>', unsafe_allow_html=True)
        st.markdown(briefing.executive_summary)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="mf-card"><h3>Expiry & Redistribution Advisory</h3>', unsafe_allow_html=True)
        st.markdown(briefing.expiry_explanation)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="mf-card"><h3>Shortage Risk Explanations</h3>', unsafe_allow_html=True)
        st.markdown(briefing.shortage_explanation)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="mf-card"><h3>Procurement Guidance</h3>', unsafe_allow_html=True)
        st.markdown(briefing.procurement_explanation)
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Ask MediFlow AI About Current Supply State")
    sample_q = st.radio(
        "Quick Sample Questions",
        [
            "Custom question",
            "Which medicines are at highest risk of stockout at Riverbend?",
            "Which batches face expiry wastage and how can we save them?",
            "What procurement orders should be placed first?",
        ],
        horizontal=True,
    )
    default_text = "" if sample_q == "Custom question" else sample_q
    user_q = st.text_input(
        "Ask an operational supply-chain question",
        value=default_text,
        placeholder="e.g. Why is Insulin Glargine flagged at Riverbend Rural Health Center?",
    )
    if st.button("Generate Grounded Explanation", type="primary"):
        answer, used_ai = ai_engine.answer_question(
            user_q, stockout_df, expiry_df, redistribution_proposals, procurement_df
        )
        source_tag = "Gemini AI (Grounded)" if used_ai else "Deterministic Engine"
        st.markdown(f"**Response ({source_tag}):**")
        st.markdown(answer)


# ---------------------------------------------------------------------------
# H. Approval Centre
# ---------------------------------------------------------------------------
def _render_approval_centre(db: DatabaseManager) -> None:
    render_page_header(
        "Approval Centre",
        "Human-in-the-loop review for simulated redistribution and procurement proposals.",
    )

    st.markdown(
        f"""
        <div class="mf-warning-banner">
            <strong>Human Sign-Off & Simulation Safeguard:</strong> {SIMULATION_DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )

    proposals_df = db.get_proposals_df()
    if proposals_df.empty:
        st.info("No proposals are currently generated.")
        return

    pending_df = proposals_df[proposals_df["status"] == "PENDING"]
    approved_cnt = int((proposals_df["status"] == "APPROVED").sum())
    rejected_cnt = int((proposals_df["status"] == "REJECTED").sum())

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Pending Review", f"{len(pending_df)}", "Awaiting human decision", "warning")
    with c2:
        render_kpi_card("Approved (Simulated)", f"{approved_cnt}", "Logged in simulation", "navy")
    with c3:
        render_kpi_card("Rejected", f"{rejected_cnt}", "Declined by reviewer", "default")

    st.markdown("<br>", unsafe_allow_html=True)

    type_filter = st.selectbox(
        "Filter Pending Proposals by Type",
        ["All Proposal Types", "REDISTRIBUTION", "PROCUREMENT"],
    )
    filtered_pending = pending_df
    if type_filter != "All Proposal Types":
        filtered_pending = filtered_pending[filtered_pending["proposal_type"] == type_filter]

    st.subheader(f"Pending Proposals ({len(filtered_pending)})")
    if filtered_pending.empty:
        st.success("All matching proposals have been reviewed.")
    else:
        for _, prop in filtered_pending.iterrows():
            pid = int(prop["id"])
            ptype = str(prop["proposal_type"])
            urgency = str(prop["urgency"])
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1])
                with top_l:
                    st.markdown(
                        f"**#{pid} [{ptype}] {prop['medicine_name']}** &nbsp; {risk_badge_html(urgency)}",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"**Route / Target:** {prop['source_facility']} → **{prop['destination_facility']}** "
                        f"| **Quantity:** {int(prop['quantity']):,} {prop['unit']} "
                        f"| **Batch:** `{prop['batch_number']}` "
                        f"| **Est. Value:** ${float(prop['estimated_cost']):,.2f}"
                    )
                    st.caption(prop["rationale"])
                with top_r:
                    st.markdown(
                        f"{risk_badge_html('Safety Passed' if prop['safety_check_passed'] else 'Review')}",
                        unsafe_allow_html=True,
                    )

                note = st.text_input(
                    "Reviewer Note (optional)",
                    key=f"note_{pid}",
                    placeholder="Optional operational note for simulation log",
                )
                b1, b2, _ = st.columns([1, 1, 4])
                with b1:
                    if st.button("Approve (Simulated)", key=f"approve_{pid}", type="primary"):
                        try:
                            msg = db.review_proposal(pid, "APPROVED", reviewer_note=note)
                            st.success(msg)
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                with b2:
                    if st.button("Reject", key=f"reject_{pid}"):
                        try:
                            msg = db.review_proposal(pid, "REJECTED", reviewer_note=note)
                            st.info(msg)
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

    st.subheader("Decision Audit Log")
    reviewed = proposals_df[proposals_df["status"] != "PENDING"]
    if reviewed.empty:
        st.caption("No proposals have been approved or rejected yet in this simulation.")
    else:
        log_df = reviewed[
            [
                "id",
                "status",
                "proposal_type",
                "medicine_name",
                "source_facility",
                "destination_facility",
                "quantity",
                "unit",
                "estimated_cost",
                "reviewer_note",
                "reviewed_at",
            ]
        ].rename(
            columns={
                "id": "ID",
                "status": "Decision",
                "proposal_type": "Type",
                "medicine_name": "Medicine",
                "source_facility": "Source",
                "destination_facility": "Destination",
                "quantity": "Qty",
                "unit": "Unit",
                "estimated_cost": "Est. Value ($)",
                "reviewer_note": "Reviewer Note",
                "reviewed_at": "Reviewed At",
            }
        )
        st.dataframe(log_df, use_container_width=True, hide_index=True)
