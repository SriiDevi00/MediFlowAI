"""Predictive stockout intelligence using deterministic safety bounds and scikit-learn demand trend modeling."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mediflow.config import (
    CRITICAL_DAYS_THRESHOLD,
    HIGH_DAYS_THRESHOLD,
    MEDIUM_DAYS_THRESHOLD,
)


def _forecast_demand_with_sklearn(
    history_group: pd.DataFrame,
    baseline_consumption: float,
    horizon_days: int = 7,
) -> tuple[float, float, str]:
    """Forecast near-term daily demand using Ridge regression on recent consumption history.

    Returns (forecast_daily_demand, trend_pct, model_method).
    """
    if history_group.empty or len(history_group) < 7 or baseline_consumption <= 0:
        return round(float(baseline_consumption), 2), 0.0, "Baseline Rate"

    ordered = history_group.sort_values("record_date")
    y = ordered["units_consumed"].to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float).reshape(-1, 1)

    model = Ridge(alpha=10.0)
    model.fit(x, y)

    future_x = np.arange(len(y), len(y) + horizon_days, dtype=float).reshape(-1, 1)
    future_preds = model.predict(future_x)
    raw_forecast = float(np.mean(future_preds))

    # Bound forecast within [0.75x, 1.35x] of baseline to prevent noisy outliers from skewing safety math
    bounded_forecast = float(
        np.clip(raw_forecast, baseline_consumption * 0.75, baseline_consumption * 1.35)
    )

    first_half = float(np.mean(y[: len(y) // 2])) if len(y) >= 4 else baseline_consumption
    trend_pct = ((bounded_forecast - first_half) / max(first_half, 0.1)) * 100.0
    return round(bounded_forecast, 2), round(trend_pct, 1), "Scikit-Learn Ridge"


def analyze_stockout_risks(
    inventory_df: pd.DataFrame,
    history_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Estimate days until stockout, predicted stockout dates, risk levels, and reasons."""
    columns = [
        "facility_name",
        "medicine_name",
        "category",
        "unit",
        "usable_qty",
        "expired_qty",
        "baseline_daily_consumption",
        "forecast_daily_demand",
        "demand_trend_pct",
        "forecast_method",
        "min_stock",
        "safety_stock",
        "supplier_lead_time_days",
        "unit_cost",
        "days_until_stockout",
        "predicted_stockout_date",
        "risk_level",
        "risk_reason",
    ]
    if inventory_df.empty:
        return pd.DataFrame(columns=columns)

    today = reference_date or date.today()
    inv = inventory_df.copy()
    inv["expiry_dt"] = pd.to_datetime(inv["expiry_date"], errors="coerce").dt.date
    inv["is_expired"] = inv["expiry_dt"].apply(lambda d: d is None or d <= today)

    hist = history_df.copy() if history_df is not None else pd.DataFrame()
    rows: list[dict] = []

    for (fac, med), group in inv.groupby(["facility_name", "medicine_name"], as_index=False):
        usable_qty = int(group.loc[~group["is_expired"], "available_qty"].sum())
        expired_qty = int(group.loc[group["is_expired"], "available_qty"].sum())

        baseline_cons = float(group["daily_consumption"].max())
        min_stock = int(group["min_stock"].max())
        safety_stock = int(group["safety_stock"].max())
        lead_time = int(group["supplier_lead_time_days"].max())
        unit_cost = float(group["unit_cost"].max())
        category = str(group["category"].iloc[0])
        unit = str(group["unit"].iloc[0])

        if not hist.empty:
            sub_hist = hist[(hist["facility_name"] == fac) & (hist["medicine_name"] == med)]
        else:
            sub_hist = pd.DataFrame()

        forecast_demand, trend_pct, method = _forecast_demand_with_sklearn(
            sub_hist, baseline_cons
        )
        effective_demand = max(forecast_demand, baseline_cons) if trend_pct > 2.0 else forecast_demand

        if effective_demand <= 0:
            days_left = 999.0
            stockout_date_str = "No Consumption"
        else:
            days_left = round(usable_qty / effective_demand, 1)
            capped_days = min(int(round(days_left)), 3650)
            stockout_date_str = (today + timedelta(days=capped_days)).isoformat()

        # Deterministic risk classification
        if usable_qty <= 0 or days_left <= CRITICAL_DAYS_THRESHOLD or usable_qty <= min_stock * 0.45:
            risk_level = "Critical"
        elif days_left <= HIGH_DAYS_THRESHOLD or usable_qty < min_stock:
            risk_level = "High"
        elif days_left <= MEDIUM_DAYS_THRESHOLD or usable_qty < (min_stock + safety_stock):
            risk_level = "Medium"
        else:
            risk_level = "Low"

        # Deterministic plain-language explanation
        reasons: list[str] = []
        if usable_qty == 0:
            reasons.append("Zero usable non-expired stock remains at this facility.")
        else:
            reasons.append(
                f"Usable stock ({usable_qty:,} {unit}) covers {days_left:.1f} days at "
                f"projected demand of {effective_demand:.1f} {unit}/day."
            )

        if usable_qty < min_stock:
            reasons.append(
                f"Current stock is {min_stock - usable_qty:,} {unit} below minimum threshold ({min_stock:,})."
            )
        elif usable_qty < (min_stock + safety_stock):
            reasons.append(
                f"Stock is encroaching on the safety buffer ({min_stock + safety_stock:,} {unit})."
            )

        if days_left <= lead_time and effective_demand > 0:
            reasons.append(
                f"Remaining cover ({days_left:.1f}d) is shorter than supplier lead time ({lead_time}d)."
            )

        if trend_pct >= 5.0:
            reasons.append(f"30-day consumption shows an upward demand trend (+{trend_pct:.1f}%).")
        if expired_qty > 0:
            reasons.append(
                f"Excluded {expired_qty:,} expired {unit} from usable supply."
            )

        rows.append(
            {
                "facility_name": fac,
                "medicine_name": med,
                "category": category,
                "unit": unit,
                "usable_qty": usable_qty,
                "expired_qty": expired_qty,
                "baseline_daily_consumption": round(baseline_cons, 2),
                "forecast_daily_demand": round(effective_demand, 2),
                "demand_trend_pct": trend_pct,
                "forecast_method": method,
                "min_stock": min_stock,
                "safety_stock": safety_stock,
                "supplier_lead_time_days": lead_time,
                "unit_cost": unit_cost,
                "days_until_stockout": days_left,
                "predicted_stockout_date": stockout_date_str,
                "risk_level": risk_level,
                "risk_reason": " ".join(reasons),
            }
        )

    result = pd.DataFrame(rows, columns=columns)
    risk_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    result["_sort"] = result["risk_level"].map(risk_order).fillna(4)
    result = result.sort_values(["_sort", "days_until_stockout", "facility_name"]).drop(
        columns=["_sort"]
    )
    return result.reset_index(drop=True)
