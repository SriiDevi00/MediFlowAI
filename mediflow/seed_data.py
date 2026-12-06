"""Realistic simulated dataset generator for MediFlow AI."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from mediflow.config import SAMPLE_CSV_PATH

FACILITIES = [
    {
        "name": "Metro General Hospital",
        "facility_type": "Tertiary Hub",
        "region": "Central District",
        "lead_time_days": 2,
        "contact_role": "Chief Supply Pharmacist",
    },
    {
        "name": "Eastview District Hospital",
        "facility_type": "Secondary Hospital",
        "region": "East Corridor",
        "lead_time_days": 3,
        "contact_role": "District Pharmacy Lead",
    },
    {
        "name": "Northside Community Clinic",
        "facility_type": "Primary Care Clinic",
        "region": "North District",
        "lead_time_days": 3,
        "contact_role": "Clinic Inventory Officer",
    },
    {
        "name": "Riverbend Rural Health Center",
        "facility_type": "Rural Health Center",
        "region": "River Valley",
        "lead_time_days": 5,
        "contact_role": "Rural Dispensary Nurse",
    },
    {
        "name": "Westgate Trauma & Surgical Center",
        "facility_type": "Specialty Surgical Center",
        "region": "West Zone",
        "lead_time_days": 2,
        "contact_role": "Perioperative Pharmacy Lead",
    },
    {
        "name": "Harborview Pediatric & Maternal Clinic",
        "facility_type": "Maternal & Pediatric Clinic",
        "region": "Harbor District",
        "lead_time_days": 4,
        "contact_role": "Maternal Health Pharmacist",
    },
]

# Asymmetric or regional transit times in days between facility pairs
_TRANSIT_DAYS: dict[tuple[str, str], int] = {
    ("Metro General Hospital", "Northside Community Clinic"): 1,
    ("Metro General Hospital", "Westgate Trauma & Surgical Center"): 1,
    ("Metro General Hospital", "Harborview Pediatric & Maternal Clinic"): 1,
    ("Metro General Hospital", "Eastview District Hospital"): 2,
    ("Metro General Hospital", "Riverbend Rural Health Center"): 2,
    ("Eastview District Hospital", "Riverbend Rural Health Center"): 2,
    ("Eastview District Hospital", "Northside Community Clinic"): 2,
    ("Eastview District Hospital", "Harborview Pediatric & Maternal Clinic"): 2,
    ("Westgate Trauma & Surgical Center", "Harborview Pediatric & Maternal Clinic"): 2,
    ("Westgate Trauma & Surgical Center", "Riverbend Rural Health Center"): 3,
    ("Northside Community Clinic", "Riverbend Rural Health Center"): 2,
}


def get_transport_lead_time(source_facility: str, destination_facility: str) -> int:
    """Return estimated inter-facility transfer lead time in days."""
    if source_facility == destination_facility:
        return 0
    key = (source_facility, destination_facility)
    rev = (destination_facility, source_facility)
    return _TRANSIT_DAYS.get(key) or _TRANSIT_DAYS.get(rev) or 2


def build_sample_inventory_records(reference_date: Optional[date] = None) -> list[dict]:
    """Create realistic multi-facility, multi-batch sample inventory records."""
    today = reference_date or date.today()

    def exp(days_offset: int) -> str:
        return (today + timedelta(days=days_offset)).isoformat()

    # Tuple format:
    # (facility, medicine, category, unit, batch, qty, daily_cons, min_stock, safety_stock, unit_cost, lead_time, expiry_offset_days, trend_slope)
    raw_rows = [
        # 1. Insulin Glargine — Metro has near-expiry surplus; Riverbend is critically short
        ("Metro General Hospital", "Insulin Glargine 100U/mL Pens", "Endocrine", "Pens", "INS-2409A", 420, 8.0, 120, 60, 14.50, 5, 28, 0.02),
        ("Metro General Hospital", "Insulin Glargine 100U/mL Pens", "Endocrine", "Pens", "INS-2501B", 280, 8.0, 120, 60, 14.50, 5, 195, 0.02),
        ("Riverbend Rural Health Center", "Insulin Glargine 100U/mL Pens", "Endocrine", "Pens", "INS-2411C", 24, 9.5, 80, 40, 14.50, 7, 110, 0.14),
        ("Northside Community Clinic", "Insulin Glargine 100U/mL Pens", "Endocrine", "Pens", "INS-2412D", 145, 6.0, 70, 35, 14.50, 5, 140, 0.03),

        # 2. Amoxicillin 500mg — Eastview has surplus; Riverbend & Northside are low
        ("Eastview District Hospital", "Amoxicillin 500mg Capsules", "Antibiotic", "Capsules", "AMX-7710A", 4800, 95.0, 1400, 600, 0.18, 4, 34, 0.01),
        ("Eastview District Hospital", "Amoxicillin 500mg Capsules", "Antibiotic", "Capsules", "AMX-7802B", 2200, 95.0, 1400, 600, 0.18, 4, 240, 0.01),
        ("Riverbend Rural Health Center", "Amoxicillin 500mg Capsules", "Antibiotic", "Capsules", "AMX-7740R", 260, 85.0, 700, 350, 0.18, 6, 150, 0.12),
        ("Northside Community Clinic", "Amoxicillin 500mg Capsules", "Antibiotic", "Capsules", "AMX-7755N", 520, 70.0, 650, 300, 0.18, 5, 130, 0.08),
        ("Metro General Hospital", "Amoxicillin 500mg Capsules", "Antibiotic", "Capsules", "AMX-7790M", 3200, 120.0, 1500, 700, 0.18, 4, 210, 0.02),

        # 3. Ceftriaxone 1g — Westgate has surplus; Harborview is critical
        ("Westgate Trauma & Surgical Center", "Ceftriaxone 1g Injection", "Antibiotic", "Vials", "CEF-3011W", 680, 14.0, 180, 90, 3.80, 4, 40, 0.01),
        ("Harborview Pediatric & Maternal Clinic", "Ceftriaxone 1g Injection", "Antibiotic", "Vials", "CEF-3022H", 42, 14.5, 140, 70, 3.80, 5, 95, 0.15),
        ("Metro General Hospital", "Ceftriaxone 1g Injection", "Antibiotic", "Vials", "CEF-3044M", 510, 22.0, 260, 120, 3.80, 4, 180, 0.04),

        # 4. Salbutamol 100mcg Inhaler — Metro has surplus approaching expiry; Northside critical
        ("Metro General Hospital", "Salbutamol 100mcg Inhaler", "Respiratory", "Inhalers", "SAL-5101M", 310, 6.0, 90, 45, 5.25, 5, 32, 0.01),
        ("Northside Community Clinic", "Salbutamol 100mcg Inhaler", "Respiratory", "Inhalers", "SAL-5120N", 28, 7.5, 75, 35, 5.25, 5, 160, 0.11),
        ("Eastview District Hospital", "Salbutamol 100mcg Inhaler", "Respiratory", "Inhalers", "SAL-5135E", 190, 8.0, 100, 50, 5.25, 5, 210, 0.02),

        # 5. Oxytocin 10 IU/mL — Eastview has cold-chain surplus; Harborview is critically low
        ("Eastview District Hospital", "Oxytocin 10 IU/mL Ampoules", "Maternal Health", "Ampoules", "OXY-9012E", 390, 7.0, 100, 50, 1.95, 4, 38, 0.00),
        ("Harborview Pediatric & Maternal Clinic", "Oxytocin 10 IU/mL Ampoules", "Maternal Health", "Ampoules", "OXY-9033H", 38, 12.0, 130, 65, 1.95, 5, 120, 0.10),

        # 6. Epinephrine 1mg/mL — Westgate surplus; Northside & Riverbend urgent
        ("Westgate Trauma & Surgical Center", "Epinephrine 1mg/mL Ampoules", "Emergency", "Ampoules", "EPI-1102W", 340, 5.5, 80, 40, 2.40, 3, 42, 0.01),
        ("Northside Community Clinic", "Epinephrine 1mg/mL Ampoules", "Emergency", "Ampoules", "EPI-1118N", 18, 4.5, 50, 25, 2.40, 5, 145, 0.06),
        ("Riverbend Rural Health Center", "Epinephrine 1mg/mL Ampoules", "Emergency", "Ampoules", "EPI-1129R", 26, 4.0, 45, 25, 2.40, 6, 175, 0.05),

        # 7. Paracetamol 500mg — Includes an EXPIRED batch + an unsafe 4-day near-expiry batch + healthy stock
        ("Northside Community Clinic", "Paracetamol 500mg Tablets", "Analgesic", "Tablets", "PCM-4001X", 450, 110.0, 1000, 500, 0.04, 3, -5, 0.00),
        ("Northside Community Clinic", "Paracetamol 500mg Tablets", "Analgesic", "Tablets", "PCM-4088N", 2400, 110.0, 1000, 500, 0.04, 3, 220, 0.02),
        ("Eastview District Hospital", "Paracetamol 500mg Tablets", "Analgesic", "Tablets", "PCM-4015E", 1200, 130.0, 1400, 600, 0.04, 4, 4, 0.01),
        ("Metro General Hospital", "Paracetamol 500mg Tablets", "Analgesic", "Tablets", "PCM-4099M", 6800, 180.0, 2000, 900, 0.04, 3, 270, 0.02),

        # 8. Normal Saline 0.9% 500mL — Westgate low; Metro healthy/surplus
        ("Metro General Hospital", "Normal Saline 0.9% 500mL", "IV Fluids", "Bags", "NSL-6201M", 1850, 48.0, 550, 250, 1.35, 4, 180, 0.02),
        ("Westgate Trauma & Surgical Center", "Normal Saline 0.9% 500mL", "IV Fluids", "Bags", "NSL-6219W", 210, 52.0, 500, 250, 1.35, 4, 155, 0.09),
        ("Harborview Pediatric & Maternal Clinic", "Normal Saline 0.9% 500mL", "IV Fluids", "Bags", "NSL-6230H", 620, 28.0, 300, 150, 1.35, 4, 190, 0.01),

        # 9. Metformin 500mg — Steady chronic care, some reorder planning
        ("Metro General Hospital", "Metformin 500mg Tablets", "Endocrine", "Tablets", "MET-8810M", 5400, 160.0, 1800, 800, 0.08, 5, 250, 0.01),
        ("Northside Community Clinic", "Metformin 500mg Tablets", "Endocrine", "Tablets", "MET-8824N", 1350, 95.0, 1100, 500, 0.08, 6, 175, 0.04),

        # 10. Azithromycin 250mg — Approaching reorder point at Riverbend
        ("Eastview District Hospital", "Azithromycin 250mg Tablets", "Antibiotic", "Tablets", "AZM-2104E", 1600, 45.0, 500, 250, 0.55, 5, 200, 0.02),
        ("Riverbend Rural Health Center", "Azithromycin 250mg Tablets", "Antibiotic", "Tablets", "AZM-2118R", 310, 32.0, 350, 175, 0.55, 6, 130, 0.06),

        # 11. Atorvastatin 20mg — Healthy chronic care stock + one local wastage watch
        ("Metro General Hospital", "Atorvastatin 20mg Tablets", "Cardiovascular", "Tablets", "ATV-3310M", 3900, 110.0, 1200, 600, 0.14, 5, 260, 0.01),
        ("Harborview Pediatric & Maternal Clinic", "Atorvastatin 20mg Tablets", "Cardiovascular", "Tablets", "ATV-3322H", 420, 5.0, 120, 60, 0.14, 5, 45, -0.02),

        # 12. Omeprazole 20mg — Healthy buffer + medium procurement watch at Westgate
        ("Westgate Trauma & Surgical Center", "Omeprazole 20mg Capsules", "Gastrointestinal", "Capsules", "OME-5502W", 980, 62.0, 750, 350, 0.11, 5, 165, 0.03),
        ("Eastview District Hospital", "Omeprazole 20mg Capsules", "Gastrointestinal", "Capsules", "OME-5519E", 2900, 75.0, 900, 450, 0.11, 5, 230, 0.01),
    ]

    records: list[dict] = []
    for row in raw_rows:
        (
            fac,
            med,
            cat,
            unit,
            batch,
            qty,
            cons,
            min_s,
            safe_s,
            cost,
            lead,
            exp_offset,
            trend_slope,
        ) = row
        records.append(
            {
                "facility_name": fac,
                "medicine_name": med,
                "category": cat,
                "unit": unit,
                "batch_number": batch,
                "available_qty": qty,
                "daily_consumption": cons,
                "min_stock": min_s,
                "safety_stock": safe_s,
                "unit_cost": cost,
                "supplier_lead_time_days": lead,
                "expiry_date": exp(exp_offset),
                "trend_slope": trend_slope,
            }
        )
    return records


def build_consumption_history(
    inventory_records: list[dict],
    days: int = 30,
    reference_date: Optional[date] = None,
    seed: int = 42,
) -> list[dict]:
    """Generate deterministic 30-day historical consumption records per (facility, medicine)."""
    today = reference_date or date.today()
    rng = np.random.default_rng(seed)

    # Deduplicate to (facility, medicine) pairs using baseline daily_consumption and trend_slope
    seen: dict[tuple[str, str], tuple[float, float]] = {}
    for rec in inventory_records:
        key = (rec["facility_name"], rec["medicine_name"])
        if key not in seen:
            seen[key] = (float(rec["daily_consumption"]), float(rec.get("trend_slope", 0.0)))

    history: list[dict] = []
    for (fac, med), (base_cons, slope) in seen.items():
        for i in range(days):
            day_date = (today - timedelta(days=(days - i))).isoformat()
            # Apply gentle linear trend + realistic daily variation
            progress = (i - days / 2) / max(days / 2, 1)
            expected = max(0.5, base_cons * (1.0 + slope * progress))
            noise = rng.normal(0.0, max(0.3, base_cons * 0.07))
            units = max(0.0, round(expected + noise, 2))
            history.append(
                {
                    "facility_name": fac,
                    "medicine_name": med,
                    "record_date": day_date,
                    "units_consumed": units,
                }
            )
    return history


def write_sample_csv(
    csv_path: Path = SAMPLE_CSV_PATH,
    reference_date: Optional[date] = None,
) -> Path:
    """Export the sample inventory records to a clean CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    records = build_sample_inventory_records(reference_date=reference_date)
    df = pd.DataFrame(records).drop(columns=["trend_slope"])
    df.to_csv(csv_path, index=False)
    return csv_path
