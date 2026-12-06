"""Input validation and sanitization helpers for MediFlow AI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional


@dataclass
class ValidationResult:
    """Result of validating an inventory or proposal input."""

    is_valid: bool
    errors: list[str]
    cleaned_data: dict


def parse_iso_date(value: str | date | datetime) -> Optional[date]:
    """Parse a date string or date object into a datetime.date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def validate_inventory_input(
    facility_name: str,
    medicine_name: str,
    category: str,
    unit: str,
    batch_number: str,
    available_qty: float,
    daily_consumption: float,
    min_stock: float,
    safety_stock: float,
    unit_cost: float,
    supplier_lead_time_days: int,
    expiry_date: str | date | datetime,
) -> ValidationResult:
    """Validate and clean fields for creating or updating an inventory batch."""
    errors: list[str] = []

    fac = (facility_name or "").strip()
    med = (medicine_name or "").strip()
    cat = (category or "General").strip()
    unt = (unit or "Units").strip()
    batch = (batch_number or "").strip().upper()

    if not fac:
        errors.append("Facility name is required.")
    if not med:
        errors.append("Medicine name is required.")
    if not batch or len(batch) < 3:
        errors.append("Batch number must be at least 3 characters.")

    try:
        qty_val = int(round(float(available_qty)))
        if qty_val < 0:
            errors.append("Available quantity cannot be negative.")
    except (TypeError, ValueError):
        qty_val = 0
        errors.append("Available quantity must be a valid number.")

    try:
        cons_val = round(float(daily_consumption), 2)
        if cons_val < 0:
            errors.append("Daily consumption cannot be negative.")
    except (TypeError, ValueError):
        cons_val = 0.0
        errors.append("Daily consumption must be a valid number.")

    try:
        min_val = int(round(float(min_stock)))
        if min_val < 0:
            errors.append("Minimum stock cannot be negative.")
    except (TypeError, ValueError):
        min_val = 0
        errors.append("Minimum stock must be a valid number.")

    try:
        safety_val = int(round(float(safety_stock)))
        if safety_val < 0:
            errors.append("Safety stock cannot be negative.")
    except (TypeError, ValueError):
        safety_val = 0
        errors.append("Safety stock must be a valid number.")

    try:
        cost_val = round(float(unit_cost), 2)
        if cost_val < 0:
            errors.append("Unit cost cannot be negative.")
    except (TypeError, ValueError):
        cost_val = 0.0
        errors.append("Unit cost must be a valid number.")

    try:
        lead_val = int(supplier_lead_time_days)
        if lead_val < 1 or lead_val > 90:
            errors.append("Supplier lead time must be between 1 and 90 days.")
    except (TypeError, ValueError):
        lead_val = 5
        errors.append("Supplier lead time must be an integer.")

    parsed_expiry = parse_iso_date(expiry_date)
    if parsed_expiry is None:
        errors.append("Expiry date must be a valid date (YYYY-MM-DD).")

    cleaned = {
        "facility_name": fac,
        "medicine_name": med,
        "category": cat,
        "unit": unt,
        "batch_number": batch,
        "available_qty": qty_val,
        "daily_consumption": cons_val,
        "min_stock": min_val,
        "safety_stock": safety_val,
        "unit_cost": cost_val,
        "supplier_lead_time_days": lead_val,
        "expiry_date": parsed_expiry.isoformat() if parsed_expiry else "",
    }
    return ValidationResult(is_valid=len(errors) == 0, errors=errors, cleaned_data=cleaned)
