"""Budget utilization tracking."""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from .db import TOTAL_BUDGET_KEY

WARNING_THRESHOLD = 0.8


def status_for(utilization: float) -> str:
    if utilization > 1.0:
        return "Exceeded"
    if utilization >= WARNING_THRESHOLD:
        return "Near limit"
    return "On track"


def budget_utilization(df: pd.DataFrame, budgets: dict[str, float], month: pd.Period,
                       today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Spending vs limit for every budget in a given month.

    For the month containing ``today`` a straight-line projection of month-end
    spend is added (spent so far ÷ days elapsed × days in month).
    """
    cols = ["budget", "limit", "spent", "remaining", "utilization", "status", "projected", "projected_status"]
    if not budgets:
        return pd.DataFrame(columns=cols)
    today = (today or pd.Timestamp.today()).normalize()
    exp = df[(df["type"] == "expense") & (df["date"].dt.to_period("M") == month)]
    by_cat = exp.groupby("category")["amount"].sum()
    total = float(exp["amount"].sum())

    days_in_month = calendar.monthrange(month.year, month.month)[1]
    in_progress = today.to_period("M") == month
    elapsed = today.day if in_progress else days_in_month

    rows = []
    for key, limit in sorted(budgets.items(), key=lambda kv: (kv[0] != TOTAL_BUDGET_KEY, kv[0])):
        spent = total if key == TOTAL_BUDGET_KEY else float(by_cat.get(key, 0.0))
        util = spent / limit if limit > 0 else np.nan
        projected = spent / elapsed * days_in_month if in_progress and elapsed > 0 else spent
        rows.append({
            "budget": "Total monthly budget" if key == TOTAL_BUDGET_KEY else key,
            "limit": float(limit),
            "spent": spent,
            "remaining": float(limit) - spent,
            "utilization": util,
            "status": status_for(util),
            "projected": projected,
            "projected_status": status_for(projected / limit) if limit > 0 else "",
        })
    out = pd.DataFrame(rows, columns=cols)
    out.attrs["in_progress"] = in_progress
    out.attrs["elapsed_days"] = elapsed
    out.attrs["days_in_month"] = days_in_month
    return out


def suggest_budgets(df: pd.DataFrame, months: int = 3) -> dict[str, float]:
    """Suggest limits from the average of the last ``months`` complete months
    (rounded up to the nearest 500)."""
    from .analytics import complete_months

    cm = complete_months(df)
    if len(cm) == 0:
        return {}
    recent = cm[-months:]
    exp = df[(df["type"] == "expense") & (df["date"].dt.to_period("M").isin(recent))]
    by = exp.groupby("category")["amount"].sum() / len(recent)
    out = {cat: float(np.ceil(v / 500) * 500) for cat, v in by.items() if v > 0}
    if out:
        out[TOTAL_BUDGET_KEY] = float(np.ceil(exp["amount"].sum() / len(recent) / 1000) * 1000)
    return out
