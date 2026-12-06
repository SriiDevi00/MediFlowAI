"""Medicine expiry intelligence using FEFO (First-Expired, First-Out) consumption modeling."""

from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd

from mediflow.config import EXPIRY_CRITICAL_DAYS, EXPIRY_WATCH_DAYS


def analyze_expiry_risks(
    inventory_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Evaluate batch expiry timelines, local consumability via FEFO, and wastage risk."""
    columns = [
        "id",
        "facility_name",
        "medicine_name",
        "category",
        "unit",
        "batch_number",
        "available_qty",
        "daily_consumption",
        "expiry_date",
        "days_to_expiry",
        "can_consume_before_expiry",
        "projected_consumed_units",
        "projected_wastage_units",
        "estimated_wastage_value",
        "expiry_risk",
        "recommended_action",
    ]
    if inventory_df.empty:
        return pd.DataFrame(columns=columns)

    today = reference_date or date.today()
    inv = inventory_df.copy()
    inv["expiry_dt"] = pd.to_datetime(inv["expiry_date"], errors="coerce").dt.date

    rows: list[dict] = []

    for (_, _), group in inv.groupby(["facility_name", "medicine_name"], as_index=False):
        # FEFO queue: consume earliest-expiring non-expired batches first
        ordered = group.sort_values("expiry_dt")
        cumulative_days_consumed = 0.0

        for _, row in ordered.iterrows():
            qty = int(row["available_qty"])
            if qty <= 0:
                continue

            daily_cons = float(row["daily_consumption"])
            exp_dt = row["expiry_dt"]
            days_to_exp = (exp_dt - today).days if exp_dt is not None else -1
            unit_cost = float(row["unit_cost"])
            unit = str(row["unit"])

            if days_to_exp <= 0:
                projected_consumed = 0
                wastage_units = qty
                can_consume = False
                expiry_risk = "Expired"
                action = (
                    f"Quarantine immediately — {qty:,} {unit} expired {abs(days_to_exp)} day(s) ago. "
                    "Do not dispense or transfer."
                )
            else:
                if daily_cons <= 0:
                    projected_consumed = 0
                else:
                    # Available consumption window after earlier-expiring FEFO batches finish
                    remaining_window_days = max(0.0, float(days_to_exp) - cumulative_days_consumed)
                    max_consumable = int(round(remaining_window_days * daily_cons))
                    projected_consumed = min(qty, max(0, max_consumable))
                    cumulative_days_consumed += projected_consumed / daily_cons

                wastage_units = max(0, qty - projected_consumed)
                can_consume = wastage_units == 0

                if days_to_exp <= EXPIRY_CRITICAL_DAYS and wastage_units > 0:
                    expiry_risk = "Critical"
                    action = (
                        f"Urgent redistribution of ~{wastage_units:,} {unit} or prioritised FEFO dispensing; "
                        f"expires in {days_to_exp} days."
                    )
                elif days_to_exp <= EXPIRY_WATCH_DAYS and wastage_units > 0:
                    expiry_risk = "High"
                    action = (
                        f"Redistribute {wastage_units:,} surplus {unit} to high-demand clinics before "
                        f"shelf life narrows ({days_to_exp} days left)."
                    )
                elif days_to_exp <= EXPIRY_WATCH_DAYS and wastage_units == 0:
                    expiry_risk = "Watch"
                    action = (
                        f"Prioritise FEFO dispensing locally; all {qty:,} {unit} projected to be "
                        f"consumed within {days_to_exp} days."
                    )
                elif wastage_units > 0:
                    expiry_risk = "Watch"
                    action = (
                        f"Slow local consumption leaves {wastage_units:,} {unit} at long-term expiry risk; "
                        "consider partial transfer."
                    )
                else:
                    expiry_risk = "Safe"
                    action = "Routine FEFO rotation; stock will be consumed well before expiry."

            wastage_value = round(wastage_units * unit_cost, 2)
            rows.append(
                {
                    "id": int(row["id"]) if "id" in row and pd.notna(row["id"]) else 0,
                    "facility_name": str(row["facility_name"]),
                    "medicine_name": str(row["medicine_name"]),
                    "category": str(row["category"]),
                    "unit": unit,
                    "batch_number": str(row["batch_number"]),
                    "available_qty": qty,
                    "daily_consumption": round(daily_cons, 2),
                    "expiry_date": exp_dt.isoformat() if exp_dt else str(row["expiry_date"]),
                    "days_to_expiry": int(days_to_exp),
                    "can_consume_before_expiry": can_consume,
                    "projected_consumed_units": int(projected_consumed),
                    "projected_wastage_units": int(wastage_units),
                    "estimated_wastage_value": wastage_value,
                    "expiry_risk": expiry_risk,
                    "recommended_action": action,
                }
            )

    result = pd.DataFrame(rows, columns=columns)
    risk_order = {"Expired": 0, "Critical": 1, "High": 2, "Watch": 3, "Safe": 4}
    result["_sort"] = result["expiry_risk"].map(risk_order).fillna(5)
    result = result.sort_values(["_sort", "days_to_expiry", "projected_wastage_units"], ascending=[True, True, False]).drop(
        columns=["_sort"]
    )
    return result.reset_index(drop=True)
