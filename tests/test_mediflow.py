"""Automated test suite for MediFlow AI core logic, safety rules, and persistence."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from mediflow.ai.decision_engine import DecisionIntelligenceEngine
from mediflow.analytics import (
    analyze_expiry_risks,
    analyze_stockout_risks,
    generate_procurement_plan,
    generate_redistribution_proposals,
)
from mediflow.config import MIN_POST_TRANSFER_SHELF_LIFE_DAYS
from mediflow.database import DatabaseManager
from mediflow.seed_data import build_sample_inventory_records, write_sample_csv
from mediflow.validation import validate_inventory_input


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager(db_path=tmp_path / "test_mediflow.db")
    db.ensure_seeded()
    return db


def test_seeding_and_sample_csv(temp_db: DatabaseManager, tmp_path: Path) -> None:
    facilities = temp_db.get_facilities_df()
    inventory = temp_db.get_inventory_df()
    history = temp_db.get_consumption_history_df()

    assert facilities["name"].nunique() >= 5
    assert inventory["medicine_name"].nunique() >= 10
    assert len(history) > 0

    csv_path = write_sample_csv(tmp_path / "sample_inventory.csv")
    assert csv_path.exists()
    assert csv_path.stat().st_size > 500


def test_validation_rejects_invalid_inputs() -> None:
    bad = validate_inventory_input(
        facility_name="",
        medicine_name="Amoxicillin",
        category="Antibiotic",
        unit="Capsules",
        batch_number="AB",
        available_qty=-10,
        daily_consumption=-1.0,
        min_stock=10,
        safety_stock=5,
        unit_cost=-2.0,
        supplier_lead_time_days=0,
        expiry_date="not-a-date",
    )
    assert not bad.is_valid
    assert len(bad.errors) >= 6


def test_inventory_crud_add_and_update(temp_db: DatabaseManager) -> None:
    valid = validate_inventory_input(
        facility_name="Metro General Hospital",
        medicine_name="Amoxicillin 500mg Capsules",
        category="Antibiotic",
        unit="Capsules",
        batch_number="AMX-TEST-01",
        available_qty=500,
        daily_consumption=20.0,
        min_stock=100,
        safety_stock=50,
        unit_cost=0.18,
        supplier_lead_time_days=4,
        expiry_date=(date.today() + timedelta(days=180)).isoformat(),
    )
    assert valid.is_valid
    rec_id = temp_db.add_inventory_record(valid.cleaned_data)
    assert rec_id > 0

    updated_data = dict(valid.cleaned_data)
    updated_data["available_qty"] = 350
    temp_db.update_inventory_record(rec_id, updated_data)

    inv = temp_db.get_inventory_df()
    row = inv[inv["id"] == rec_id].iloc[0]
    assert int(row["available_qty"]) == 350


def test_stockout_excludes_expired_stock(temp_db: DatabaseManager) -> None:
    inv = temp_db.get_inventory_df()
    hist = temp_db.get_consumption_history_df()
    stockouts = analyze_stockout_risks(inv, hist)

    assert not stockouts.empty
    assert set(stockouts["risk_level"]).issubset({"Critical", "High", "Medium", "Low"})
    assert "Critical" in set(stockouts["risk_level"])

    # Northside Paracetamol has 450 expired + 2400 usable -> usable_qty must exclude the 450 expired units
    pcm_north = stockouts[
        (stockouts["facility_name"] == "Northside Community Clinic")
        & (stockouts["medicine_name"] == "Paracetamol 500mg Tablets")
    ].iloc[0]
    assert int(pcm_north["expired_qty"]) == 450
    assert int(pcm_north["usable_qty"]) == 2400


def test_expiry_and_redistribution_safety_rules(temp_db: DatabaseManager) -> None:
    inv = temp_db.get_inventory_df()
    hist = temp_db.get_consumption_history_df()
    stockouts = analyze_stockout_risks(inv, hist)
    expiry = analyze_expiry_risks(inv)

    assert "Expired" in set(expiry["expiry_risk"])
    assert "Critical" in set(expiry["expiry_risk"])

    proposals, excluded = generate_redistribution_proposals(inv, stockouts, expiry)
    assert len(proposals) > 0
    assert len(excluded) >= 2  # Expired PCM-4001X and 4-day PCM-4015E must be blocked

    for prop in proposals:
        # Never transfer expired or insufficient shelf-life stock
        assert prop["days_to_expiry"] - prop["transport_lead_time_days"] > MIN_POST_TRANSFER_SHELF_LIFE_DAYS
        # Source must retain full minimum + safety stock
        assert prop["source_remaining_stock"] >= prop["source_reserve_floor"]
        assert prop["safety_check_passed"] is True


def test_procurement_and_approval_simulation(temp_db: DatabaseManager) -> None:
    inv = temp_db.get_inventory_df()
    hist = temp_db.get_consumption_history_df()
    stockouts = analyze_stockout_risks(inv, hist)
    expiry = analyze_expiry_risks(inv)
    redist, _ = generate_redistribution_proposals(inv, stockouts, expiry)
    proc_df, proc_proposals = generate_procurement_plan(stockouts, redist)

    assert not proc_df.empty
    assert len(proc_proposals) > 0

    all_props = redist + proc_proposals
    temp_db.sync_proposals(all_props)
    proposals_df = temp_db.get_proposals_df(status_filter="PENDING")
    assert len(proposals_df) == len(all_props)

    # Approve one redistribution proposal in simulation
    redist_row = proposals_df[proposals_df["proposal_type"] == "REDISTRIBUTION"].iloc[0]
    msg = temp_db.review_proposal(int(redist_row["id"]), "APPROVED", reviewer_note="Verified in test")
    assert "approved" in msg.lower()

    updated_props = temp_db.get_proposals_df()
    reviewed = updated_props[updated_props["id"] == int(redist_row["id"])].iloc[0]
    assert reviewed["status"] == "APPROVED"


def test_ai_deterministic_fallback_without_api_key(temp_db: DatabaseManager) -> None:
    inv = temp_db.get_inventory_df()
    hist = temp_db.get_consumption_history_df()
    stockouts = analyze_stockout_risks(inv, hist)
    expiry = analyze_expiry_risks(inv)
    redist, _ = generate_redistribution_proposals(inv, stockouts, expiry)
    proc_df, _ = generate_procurement_plan(stockouts, redist)

    engine = DecisionIntelligenceEngine(api_key="")
    assert not engine.is_gemini_configured

    briefing = engine.generate_briefing(stockouts, expiry, redist, proc_df)
    assert briefing.used_gemini is False
    assert "Deterministic" in briefing.mode_label
    assert len(briefing.executive_summary) > 30

    answer, used_ai = engine.answer_question(
        "What is the risk for Insulin Glargine at Riverbend?",
        stockouts,
        expiry,
        redist,
        proc_df,
    )
    assert used_ai is False
    assert "Insulin" in answer
