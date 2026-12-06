"""Main Streamlit entrypoint for MediFlow AI."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from mediflow.ai.decision_engine import DecisionIntelligenceEngine
from mediflow.analytics import (
    analyze_expiry_risks,
    analyze_stockout_risks,
    generate_procurement_plan,
    generate_redistribution_proposals,
)
from mediflow.config import APP_NAME, APP_TAGLINE, NAV_PAGES, SIMULATION_DISCLAIMER
from mediflow.database import DatabaseManager
from mediflow.ui import apply_custom_theme, render_page

load_dotenv()


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Medicine Supply Intelligence",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_theme()

    db = DatabaseManager()
    db.ensure_seeded()

    # Sidebar Navigation & Controls
    with st.sidebar:
        st.markdown(f"## {APP_NAME}")
        st.caption(APP_TAGLINE)
        st.markdown("---")

        selected_page = st.radio(
            "Navigation",
            NAV_PAGES,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("#### AI Configuration (Optional)")
        env_key_present = bool(os.getenv("GEMINI_API_KEY", "").strip())
        session_key = st.text_input(
            "Gemini API Key",
            type="password",
            value=st.session_state.get("gemini_api_key", ""),
            placeholder="Optional — runs offline without key",
            help="Stored in memory for this browser session only. Leave blank to use deterministic mode.",
        )
        st.session_state["gemini_api_key"] = session_key

        effective_key = session_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
        if effective_key:
            st.caption("Status: Gemini API Key Configured")
        elif env_key_present:
            st.caption("Status: Gemini Environment Key Active")
        else:
            st.caption("Status: Deterministic Fallback Mode")

        st.markdown("---")
        if st.button("Reset Demo Dataset", use_container_width=True):
            db.reset_to_demo_data()
            st.success("Simulated demo dataset restored.")
            st.rerun()

        st.caption("Simulated healthcare supply data only. Not clinically validated.")

    # Load data and run deterministic analytics pipeline
    facilities_df = db.get_facilities_df()
    inventory_df = db.get_inventory_df()
    history_df = db.get_consumption_history_df()

    stockout_df = analyze_stockout_risks(inventory_df, history_df)
    expiry_df = analyze_expiry_risks(inventory_df)
    redistribution_proposals, excluded_batches = generate_redistribution_proposals(
        inventory_df, stockout_df, expiry_df
    )
    procurement_df, procurement_proposals = generate_procurement_plan(
        stockout_df, redistribution_proposals
    )

    # Sync pending proposals cleanly into SQLite for the Approval Centre
    db.sync_proposals(redistribution_proposals + procurement_proposals)

    ai_engine = DecisionIntelligenceEngine(api_key=effective_key)

    render_page(
        page_name=selected_page,
        db=db,
        inventory_df=inventory_df,
        facilities_df=facilities_df,
        history_df=history_df,
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        redistribution_proposals=redistribution_proposals,
        excluded_batches=excluded_batches,
        procurement_df=procurement_df,
        ai_engine=ai_engine,
    )

    st.markdown("---")
    st.caption(SIMULATION_DISCLAIMER)


if __name__ == "__main__":
    main()
