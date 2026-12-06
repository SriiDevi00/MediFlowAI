"""Intelligent procurement planning module for MediFlow AI."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd

from mediflow.config import PROCUREMENT_HORIZON_DAYS, TARGET_STOCK_COVER_DAYS


def generate_procurement_plan(
    stockout_df: pd.DataFrame,
    redistribution_proposals: Optional[list[dict]] = None,
    reference_date: Optional[date] = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Compute future demand, reorder points, recommended purchase quantities, and reorder dates.

    Accounts for safe pending/proposed inbound redistributions so the organization does not
    over-order when safe internal transfers can cover part of the deficit.
    """
    columns = [
        "facility_name",
        "medicine_name",
        "unit",
        "usable_qty",
        "inbound_redistribution_qty",
        "effective_stock_after_transfer",
        "forecast_daily_demand",
        "supplier_lead_time_days",
        "reorder_point",
        "target_stock_level",
        "recommended_order_qty",
        "estimated_order_cost",
        "suggested_reorder_date",
        "urgency",
        "procurement_rationale",
    ]
    if stockout_df.empty:
        return pd.DataFrame(columns=columns), []

    today = reference_date or date.today()
    inbound_map: dict[tuple[str, str], int] = {}
    for prop in redistribution_proposals or []:
        key = (prop["destination_facility"], prop["medicine_name"])
        inbound_map[key] = inbound_map.get(key, 0) + int(prop["quantity"])

    plan_rows: list[dict] = []
    proposals: list[dict] = []

    for _, row in stockout_df.iterrows():
        fac = str(row["facility_name"])
        med = str(row["medicine_name"])
        unit = str(row["unit"])
        usable = int(row["usable_qty"])
        demand = float(row["forecast_daily_demand"])
        lead_time = int(row["supplier_lead_time_days"])
        min_stock = int(row["min_stock"])
        safety_stock = int(row["safety_stock"])
        unit_cost = float(row["unit_cost"])

        inbound = inbound_map.get((fac, med), 0)
        effective_stock = usable + inbound

        lead_demand = demand * lead_time
        reorder_point = max(min_stock, int(round(lead_demand + safety_stock)))
        target_level = max(
            reorder_point + int(round(demand * 14)),
            int(round(demand * TARGET_STOCK_COVER_DAYS)) + safety_stock,
        )

        # Days until effective stock hits the reorder point
        if demand <= 0:
            days_to_reorder = 999
        elif effective_stock <= reorder_point:
            days_to_reorder = 0
        else:
            days_to_reorder = int((effective_stock - reorder_point) // max(demand, 0.1))

        if days_to_reorder <= PROCUREMENT_HORIZON_DAYS:
            raw_order = max(0, target_level - effective_stock)
            # Round up cleanly to nearest 10 for large tablet counts, else nearest 5 or 1
            if raw_order >= 200:
                order_qty = int(((raw_order + 9) // 10) * 10)
            elif raw_order >= 20:
                order_qty = int(((raw_order + 4) // 5) * 5)
            else:
                order_qty = int(raw_order)
        else:
            order_qty = 0

        reorder_date = (today + timedelta(days=min(days_to_reorder, 365))).isoformat()
        est_cost = round(order_qty * unit_cost, 2)

        if order_qty <= 0:
            urgency = "Not Required"
            rationale = (
                f"Effective stock ({effective_stock:,} {unit}) exceeds reorder point "
                f"({reorder_point:,} {unit}) for at least {days_to_reorder} days."
            )
        else:
            if effective_stock <= safety_stock or days_to_reorder == 0:
                urgency = "Critical" if row["risk_level"] == "Critical" else "High"
            else:
                urgency = "Medium"

            inbound_note = (
                f" (includes {inbound:,} {unit} planned inbound redistribution)"
                if inbound > 0
                else ""
            )
            rationale = (
                f"Projected demand of {demand:.1f} {unit}/day with {lead_time}d supplier lead time "
                f"sets reorder point at {reorder_point:,} {unit}. Effective stock is {effective_stock:,} "
                f"{unit}{inbound_note}; order {order_qty:,} {unit} by {reorder_date} to restore "
                f"{TARGET_STOCK_COVER_DAYS}-day coverage + safety buffer."
            )

            proposals.append(
                {
                    "proposal_key": f"PROC::{med}::{fac}",
                    "proposal_type": "PROCUREMENT",
                    "medicine_name": med,
                    "source_facility": "External Approved Supplier",
                    "destination_facility": fac,
                    "batch_number": "NEW-PO",
                    "quantity": order_qty,
                    "unit": unit,
                    "estimated_cost": est_cost,
                    "urgency": urgency,
                    "safety_check_passed": True,
                    "rationale": rationale,
                }
            )

        plan_rows.append(
            {
                "facility_name": fac,
                "medicine_name": med,
                "unit": unit,
                "usable_qty": usable,
                "inbound_redistribution_qty": inbound,
                "effective_stock_after_transfer": effective_stock,
                "forecast_daily_demand": round(demand, 2),
                "supplier_lead_time_days": lead_time,
                "reorder_point": reorder_point,
                "target_stock_level": target_level,
                "recommended_order_qty": order_qty,
                "estimated_order_cost": est_cost,
                "suggested_reorder_date": reorder_date if order_qty > 0 else "Beyond 14d Horizon",
                "urgency": urgency,
                "procurement_rationale": rationale,
            }
        )

    df = pd.DataFrame(plan_rows, columns=columns)
    urg_rank = {"Critical": 0, "High": 1, "Medium": 2, "Not Required": 3}
    df["_sort"] = df["urgency"].map(urg_rank).fillna(4)
    df = df.sort_values(["_sort", "estimated_order_cost"], ascending=[True, False]).drop(
        columns=["_sort"]
    )
    proposals.sort(key=lambda p: (urg_rank.get(p["urgency"], 4), -p["estimated_cost"]))
    return df.reset_index(drop=True), proposals
