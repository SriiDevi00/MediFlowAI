"""SQLite database management and persistence for MediFlow AI."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from mediflow.config import DB_PATH, SAMPLE_CSV_PATH
from mediflow.seed_data import (
    FACILITIES,
    build_consumption_history,
    build_sample_inventory_records,
    write_sample_csv,
)


class DatabaseManager:
    """Handles SQLite schema creation, seeding, CRUD operations, and proposal state."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facilities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    facility_type TEXT NOT NULL,
                    region TEXT NOT NULL,
                    lead_time_days INTEGER NOT NULL DEFAULT 3,
                    contact_role TEXT NOT NULL DEFAULT 'Pharmacy Lead'
                );

                CREATE TABLE IF NOT EXISTS inventory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    facility_name TEXT NOT NULL,
                    medicine_name TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'General',
                    unit TEXT NOT NULL DEFAULT 'Units',
                    batch_number TEXT NOT NULL,
                    available_qty INTEGER NOT NULL DEFAULT 0,
                    daily_consumption REAL NOT NULL DEFAULT 0.0,
                    min_stock INTEGER NOT NULL DEFAULT 0,
                    safety_stock INTEGER NOT NULL DEFAULT 0,
                    unit_cost REAL NOT NULL DEFAULT 0.0,
                    supplier_lead_time_days INTEGER NOT NULL DEFAULT 5,
                    expiry_date TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(facility_name, medicine_name, batch_number)
                );

                CREATE TABLE IF NOT EXISTS consumption_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    facility_name TEXT NOT NULL,
                    medicine_name TEXT NOT NULL,
                    record_date TEXT NOT NULL,
                    units_consumed REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    proposal_key TEXT NOT NULL UNIQUE,
                    proposal_type TEXT NOT NULL,
                    medicine_name TEXT NOT NULL,
                    source_facility TEXT,
                    destination_facility TEXT NOT NULL,
                    batch_number TEXT,
                    quantity INTEGER NOT NULL,
                    unit TEXT NOT NULL,
                    estimated_cost REAL NOT NULL DEFAULT 0.0,
                    urgency TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    safety_check_passed INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    reviewer_note TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                """
            )

    def ensure_seeded(self) -> None:
        """Seed demo facilities, inventory, and consumption history if empty."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM inventory").fetchone()[0]
        if count == 0:
            self.reset_to_demo_data()

    def reset_to_demo_data(self) -> None:
        """Clear and re-populate SQLite with the fresh simulated dataset."""
        records = build_sample_inventory_records()
        history = build_consumption_history(records)
        now = datetime.now().isoformat(timespec="seconds")

        if not SAMPLE_CSV_PATH.exists():
            write_sample_csv(SAMPLE_CSV_PATH)

        with self._connect() as conn:
            conn.execute("DELETE FROM proposals")
            conn.execute("DELETE FROM consumption_history")
            conn.execute("DELETE FROM inventory")
            conn.execute("DELETE FROM facilities")

            conn.executemany(
                """
                INSERT INTO facilities (name, facility_type, region, lead_time_days, contact_role)
                VALUES (:name, :facility_type, :region, :lead_time_days, :contact_role)
                """,
                FACILITIES,
            )

            inv_rows = [
                {
                    "facility_name": r["facility_name"],
                    "medicine_name": r["medicine_name"],
                    "category": r["category"],
                    "unit": r["unit"],
                    "batch_number": r["batch_number"],
                    "available_qty": r["available_qty"],
                    "daily_consumption": r["daily_consumption"],
                    "min_stock": r["min_stock"],
                    "safety_stock": r["safety_stock"],
                    "unit_cost": r["unit_cost"],
                    "supplier_lead_time_days": r["supplier_lead_time_days"],
                    "expiry_date": r["expiry_date"],
                    "updated_at": now,
                }
                for r in records
            ]
            conn.executemany(
                """
                INSERT INTO inventory (
                    facility_name, medicine_name, category, unit, batch_number,
                    available_qty, daily_consumption, min_stock, safety_stock,
                    unit_cost, supplier_lead_time_days, expiry_date, updated_at
                ) VALUES (
                    :facility_name, :medicine_name, :category, :unit, :batch_number,
                    :available_qty, :daily_consumption, :min_stock, :safety_stock,
                    :unit_cost, :supplier_lead_time_days, :expiry_date, :updated_at
                )
                """,
                inv_rows,
            )

            conn.executemany(
                """
                INSERT INTO consumption_history (facility_name, medicine_name, record_date, units_consumed)
                VALUES (:facility_name, :medicine_name, :record_date, :units_consumed)
                """,
                history,
            )

    def get_facilities_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM facilities ORDER BY name", conn)

    def get_inventory_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM inventory ORDER BY facility_name, medicine_name, expiry_date",
                conn,
            )

    def get_consumption_history_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM consumption_history ORDER BY facility_name, medicine_name, record_date",
                conn,
            )

    def add_inventory_record(self, data: dict) -> int:
        """Insert a new inventory batch or raise ValueError on duplicate."""
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            # Ensure facility exists if user entered a custom facility
            existing_fac = conn.execute(
                "SELECT 1 FROM facilities WHERE name = ?", (data["facility_name"],)
            ).fetchone()
            if not existing_fac:
                conn.execute(
                    """
                    INSERT INTO facilities (name, facility_type, region, lead_time_days, contact_role)
                    VALUES (?, 'Healthcare Facility', 'Regional Network', 3, 'Inventory Lead')
                    """,
                    (data["facility_name"],),
                )

            existing_batch = conn.execute(
                """
                SELECT id FROM inventory
                WHERE facility_name = ? AND medicine_name = ? AND batch_number = ?
                """,
                (data["facility_name"], data["medicine_name"], data["batch_number"]),
            ).fetchone()
            if existing_batch:
                raise ValueError(
                    f"Batch {data['batch_number']} for {data['medicine_name']} at {data['facility_name']} already exists."
                )

            cursor = conn.execute(
                """
                INSERT INTO inventory (
                    facility_name, medicine_name, category, unit, batch_number,
                    available_qty, daily_consumption, min_stock, safety_stock,
                    unit_cost, supplier_lead_time_days, expiry_date, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["facility_name"],
                    data["medicine_name"],
                    data["category"],
                    data["unit"],
                    data["batch_number"],
                    data["available_qty"],
                    data["daily_consumption"],
                    data["min_stock"],
                    data["safety_stock"],
                    data["unit_cost"],
                    data["supplier_lead_time_days"],
                    data["expiry_date"],
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def update_inventory_record(self, record_id: int, data: dict) -> None:
        """Update an existing inventory batch by ID."""
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM inventory WHERE id = ?", (record_id,)).fetchone()
            if not row:
                raise ValueError(f"Inventory record #{record_id} was not found.")
            conn.execute(
                """
                UPDATE inventory
                SET facility_name = ?,
                    medicine_name = ?,
                    category = ?,
                    unit = ?,
                    batch_number = ?,
                    available_qty = ?,
                    daily_consumption = ?,
                    min_stock = ?,
                    safety_stock = ?,
                    unit_cost = ?,
                    supplier_lead_time_days = ?,
                    expiry_date = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    data["facility_name"],
                    data["medicine_name"],
                    data["category"],
                    data["unit"],
                    data["batch_number"],
                    data["available_qty"],
                    data["daily_consumption"],
                    data["min_stock"],
                    data["safety_stock"],
                    data["unit_cost"],
                    data["supplier_lead_time_days"],
                    data["expiry_date"],
                    now,
                    record_id,
                ),
            )

    def sync_proposals(self, generated_proposals: list[dict]) -> None:
        """Upsert current pending proposals while preserving reviewed proposal history."""
        now = datetime.now().isoformat(timespec="seconds")
        active_keys = {p["proposal_key"] for p in generated_proposals}

        with self._connect() as conn:
            # Remove stale PENDING proposals that no longer apply after inventory edits
            pending_rows = conn.execute(
                "SELECT id, proposal_key FROM proposals WHERE status = 'PENDING'"
            ).fetchall()
            for row in pending_rows:
                if row["proposal_key"] not in active_keys:
                    conn.execute("DELETE FROM proposals WHERE id = ?", (row["id"],))

            for prop in generated_proposals:
                existing = conn.execute(
                    "SELECT id, status FROM proposals WHERE proposal_key = ?",
                    (prop["proposal_key"],),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO proposals (
                            proposal_key, proposal_type, medicine_name,
                            source_facility, destination_facility, batch_number,
                            quantity, unit, estimated_cost, urgency, rationale,
                            safety_check_passed, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                        """,
                        (
                            prop["proposal_key"],
                            prop["proposal_type"],
                            prop["medicine_name"],
                            prop.get("source_facility"),
                            prop["destination_facility"],
                            prop.get("batch_number"),
                            int(prop["quantity"]),
                            prop["unit"],
                            float(prop.get("estimated_cost", 0.0)),
                            prop["urgency"],
                            prop["rationale"],
                            1 if prop.get("safety_check_passed", True) else 0,
                            now,
                        ),
                    )
                elif existing["status"] == "PENDING":
                    conn.execute(
                        """
                        UPDATE proposals
                        SET quantity = ?, estimated_cost = ?, urgency = ?, rationale = ?
                        WHERE id = ?
                        """,
                        (
                            int(prop["quantity"]),
                            float(prop.get("estimated_cost", 0.0)),
                            prop["urgency"],
                            prop["rationale"],
                            existing["id"],
                        ),
                    )

    def get_proposals_df(self, status_filter: Optional[str] = None) -> pd.DataFrame:
        with self._connect() as conn:
            if status_filter:
                return pd.read_sql_query(
                    "SELECT * FROM proposals WHERE status = ? ORDER BY created_at DESC, id DESC",
                    conn,
                    params=(status_filter,),
                )
            return pd.read_sql_query(
                "SELECT * FROM proposals ORDER BY CASE status WHEN 'PENDING' THEN 0 ELSE 1 END, id DESC",
                conn,
            )

    def review_proposal(
        self,
        proposal_id: int,
        decision: str,
        reviewer_note: str = "",
        apply_simulation_effect: bool = True,
    ) -> str:
        """Approve or reject a simulated proposal. Never executes real-world movement."""
        normalized = decision.strip().upper()
        if normalized not in {"APPROVED", "REJECTED"}:
            raise ValueError("Decision must be APPROVED or REJECTED.")

        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            prop = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
            if not prop:
                raise ValueError(f"Proposal #{proposal_id} not found.")
            if prop["status"] != "PENDING":
                raise ValueError(f"Proposal #{proposal_id} has already been {prop['status'].lower()}.")

            message = f"Simulated proposal #{proposal_id} marked as {normalized}."

            if normalized == "APPROVED" and apply_simulation_effect and prop["proposal_type"] == "REDISTRIBUTION":
                src_row = conn.execute(
                    """
                    SELECT * FROM inventory
                    WHERE facility_name = ? AND medicine_name = ? AND batch_number = ?
                    """,
                    (prop["source_facility"], prop["medicine_name"], prop["batch_number"]),
                ).fetchone()
                if src_row and int(src_row["available_qty"]) >= int(prop["quantity"]):
                    new_src_qty = int(src_row["available_qty"]) - int(prop["quantity"])
                    conn.execute(
                        "UPDATE inventory SET available_qty = ?, updated_at = ? WHERE id = ?",
                        (new_src_qty, now, src_row["id"]),
                    )
                    # Find destination defaults if destination already tracks this medicine
                    dst_template = conn.execute(
                        """
                        SELECT * FROM inventory
                        WHERE facility_name = ? AND medicine_name = ?
                        LIMIT 1
                        """,
                        (prop["destination_facility"], prop["medicine_name"]),
                    ).fetchone()
                    transfer_batch = f"{prop['batch_number']}-TRF"
                    existing_dst_batch = conn.execute(
                        """
                        SELECT id, available_qty FROM inventory
                        WHERE facility_name = ? AND medicine_name = ? AND batch_number = ?
                        """,
                        (prop["destination_facility"], prop["medicine_name"], transfer_batch),
                    ).fetchone()
                    if existing_dst_batch:
                        conn.execute(
                            "UPDATE inventory SET available_qty = ?, updated_at = ? WHERE id = ?",
                            (
                                int(existing_dst_batch["available_qty"]) + int(prop["quantity"]),
                                now,
                                existing_dst_batch["id"],
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO inventory (
                                facility_name, medicine_name, category, unit, batch_number,
                                available_qty, daily_consumption, min_stock, safety_stock,
                                unit_cost, supplier_lead_time_days, expiry_date, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                prop["destination_facility"],
                                prop["medicine_name"],
                                src_row["category"],
                                src_row["unit"],
                                transfer_batch,
                                int(prop["quantity"]),
                                dst_template["daily_consumption"] if dst_template else src_row["daily_consumption"],
                                dst_template["min_stock"] if dst_template else src_row["min_stock"],
                                dst_template["safety_stock"] if dst_template else src_row["safety_stock"],
                                src_row["unit_cost"],
                                dst_template["supplier_lead_time_days"] if dst_template else src_row["supplier_lead_time_days"],
                                src_row["expiry_date"],
                                now,
                            ),
                        )
                    message = (
                        f"Simulated transfer approved: {prop['quantity']} {prop['unit']} of "
                        f"{prop['medicine_name']} moved in local simulation from "
                        f"{prop['source_facility']} to {prop['destination_facility']}."
                    )

            conn.execute(
                """
                UPDATE proposals
                SET status = ?, reviewer_note = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (normalized, reviewer_note.strip(), now, proposal_id),
            )
            return message
