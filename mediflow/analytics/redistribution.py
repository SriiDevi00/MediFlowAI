"""Smart resource redistribution engine respecting safety stock, lead time, and expiry safety."""

from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd

from mediflow.config import MIN_POST_TRANSFER_SHELF_LIFE_DAYS, TARGET_STOCK_COVER_DAYS
from mediflow.seed_data import get_transport_lead_time


def generate_redistribution_proposals(
    inventory_df: pd.DataFrame,
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> tuple[list[dict], list[dict]]:
    """Match surplus non-expired batches to facilities facing shortages.

    Returns:
        (proposals, excluded_batches_notes)
    Hard safety constraints:
        1. Never recommend expired batches.
        2. Never transfer batches where (days_to_expiry - transport_lead_time) <= MIN_POST_TRANSFER_SHELF_LIFE_DAYS.
        3. Always keep remaining usable stock at source >= (min_stock + safety_stock).
        4. Cap transfer quantity to what the destination needs and can consume before batch expiry.
    """
    if inventory_df.empty or stockout_df.empty or expiry_df.empty:
        return [], []

    today = reference_date or date.today()
    proposals: list[dict] = []
    excluded_notes: list[dict] = []

    # Track remaining usable stock per (facility, medicine) so multiple batch transfers never breach source safety buffer
    facility_usable: dict[tuple[str, str], int] = {
        (row["facility_name"], row["medicine_name"]): int(row["usable_qty"])
        for _, row in stockout_df.iterrows()
    }
    facility_reserve: dict[tuple[str, str], int] = {
        (row["facility_name"], row["medicine_name"]): int(row["min_stock"]) + int(row["safety_stock"])
        for _, row in stockout_df.iterrows()
    }

    # Build destination needs queue (Critical, High, Medium risks)
    deficits: dict[str, list[dict]] = {}
    for _, row in stockout_df.iterrows():
        if row["risk_level"] not in {"Critical", "High", "Medium"}:
            continue
        target_buffer = max(
            int(row["min_stock"]) + int(row["safety_stock"]),
            int(round(float(row["forecast_daily_demand"]) * min(TARGET_STOCK_COVER_DAYS, 21))),
        )
        needed = max(0, target_buffer - int(row["usable_qty"]))
        if needed <= 0:
            continue
        deficits.setdefault(row["medicine_name"], []).append(
            {
                "facility_name": row["facility_name"],
                "medicine_name": row["medicine_name"],
                "unit": row["unit"],
                "unit_cost": float(row["unit_cost"]),
                "risk_level": row["risk_level"],
                "usable_qty": int(row["usable_qty"]),
                "days_until_stockout": float(row["days_until_stockout"]),
                "forecast_daily_demand": float(row["forecast_daily_demand"]),
                "needed_qty": needed,
            }
        )

    # Sort each medicine's destinations by severity (Critical first, lowest days_until_stockout first)
    risk_rank = {"Critical": 0, "High": 1, "Medium": 2}
    for med in deficits:
        deficits[med].sort(key=lambda d: (risk_rank.get(d["risk_level"], 3), d["days_until_stockout"]))

    # Candidate source batches: prioritize batches with wastage risk / near expiry (but still safe!)
    inv_lookup = inventory_df.set_index(["facility_name", "medicine_name", "batch_number"])

    exp_sorted = expiry_df.sort_values(
        ["projected_wastage_units", "days_to_expiry"], ascending=[False, True]
    )

    for _, batch in exp_sorted.iterrows():
        src_fac = str(batch["facility_name"])
        med = str(batch["medicine_name"])
        batch_no = str(batch["batch_number"])
        qty = int(batch["available_qty"])
        days_to_exp = int(batch["days_to_expiry"])
        unit = str(batch["unit"])

        if qty <= 0:
            continue

        # Explicit safety exclusion logging for expired or ultra-short-life batches
        if days_to_exp <= 0:
            excluded_notes.append(
                {
                    "facility_name": src_fac,
                    "medicine_name": med,
                    "batch_number": batch_no,
                    "quantity": qty,
                    "reason": f"Expired ({abs(days_to_exp)}d ago) — blocked from redistribution.",
                }
            )
            continue

        if days_to_exp <= MIN_POST_TRANSFER_SHELF_LIFE_DAYS + 1:
            excluded_notes.append(
                {
                    "facility_name": src_fac,
                    "medicine_name": med,
                    "batch_number": batch_no,
                    "quantity": qty,
                    "reason": (
                        f"Only {days_to_exp}d shelf life left — insufficient after transit and "
                        f"{MIN_POST_TRANSFER_SHELF_LIFE_DAYS}d minimum safety margin."
                    ),
                }
            )
            continue

        key = (src_fac, med)
        total_usable = facility_usable.get(key, 0)
        reserve = facility_reserve.get(key, 0)
        transferable_from_reserve = max(0, total_usable - reserve)
        transferable_qty = min(qty, transferable_from_reserve)

        if transferable_qty <= 0:
            continue

        dest_list = deficits.get(med, [])
        if not dest_list:
            continue

        try:
            unit_cost = float(inv_lookup.loc[(src_fac, med, batch_no), "unit_cost"])
        except KeyError:
            unit_cost = 0.0

        for dest in dest_list:
            if transferable_qty <= 0:
                break
            if dest["facility_name"] == src_fac or dest["needed_qty"] <= 0:
                continue

            lead_time = get_transport_lead_time(src_fac, dest["facility_name"])
            remaining_shelf_after_transit = days_to_exp - lead_time

            if remaining_shelf_after_transit <= MIN_POST_TRANSFER_SHELF_LIFE_DAYS:
                continue

            # Destination must be able to consume transferred stock before expiry
            dest_demand = max(0.1, float(dest["forecast_daily_demand"]))
            max_consumable_at_dest = int(remaining_shelf_after_transit * dest_demand * 0.9)
            if max_consumable_at_dest <= 0:
                continue

            alloc_qty = min(transferable_qty, dest["needed_qty"], max_consumable_at_dest)
            if alloc_qty <= 0:
                continue

            # Update running balances
            transferable_qty -= alloc_qty
            facility_usable[key] -= alloc_qty
            dest["needed_qty"] -= alloc_qty

            post_transfer_days = round(
                (dest["usable_qty"] + alloc_qty) / dest_demand, 1
            )
            dest["usable_qty"] += alloc_qty
            source_remaining = facility_usable[key]

            wastage_prevented = min(alloc_qty, int(batch["projected_wastage_units"]))
            wastage_saved_value = round(wastage_prevented * unit_cost, 2)
            transfer_value = round(alloc_qty * unit_cost, 2)

            urgency = "Critical" if dest["risk_level"] == "Critical" or days_to_exp <= 30 else dest["risk_level"]
            proposal_key = f"REDIST::{med}::{src_fac}::{batch_no}::{dest['facility_name']}"

            rationale = (
                f"{dest['facility_name']} has {dest['risk_level']} shortage risk "
                f"({dest['days_until_stockout']:.1f}d cover left). {src_fac} holds surplus batch "
                f"{batch_no} (expires in {days_to_exp}d). Transferring {alloc_qty:,} {unit} "
                f"({lead_time}d transit) keeps source at {source_remaining:,} {unit} (>= {reserve:,} "
                f"min+safety) and extends destination cover to ~{post_transfer_days:.1f} days."
            )

            proposals.append(
                {
                    "proposal_key": proposal_key,
                    "proposal_type": "REDISTRIBUTION",
                    "medicine_name": med,
                    "source_facility": src_fac,
                    "destination_facility": dest["facility_name"],
                    "batch_number": batch_no,
                    "quantity": int(alloc_qty),
                    "unit": unit,
                    "unit_cost": unit_cost,
                    "estimated_cost": transfer_value,
                    "wastage_saved_value": wastage_saved_value,
                    "transport_lead_time_days": lead_time,
                    "batch_expiry": str(batch["expiry_date"]),
                    "days_to_expiry": days_to_exp,
                    "source_remaining_stock": int(source_remaining),
                    "source_reserve_floor": int(reserve),
                    "dest_post_transfer_days": post_transfer_days,
                    "urgency": urgency,
                    "safety_check_passed": True,
                    "rationale": rationale,
                    "generated_on": today.isoformat(),
                }
            )

    urgency_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    proposals.sort(key=lambda p: (urgency_rank.get(p["urgency"], 4), -p["wastage_saved_value"]))
    return proposals, excluded_notes
