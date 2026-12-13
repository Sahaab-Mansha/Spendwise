"""Savings goals: how much is saved, how much is left, and whether the pace is enough.

Two ways to track a goal:

* ``auto``   – progress is the amount already saved plus the net savings
               (income − expenses) of every imported transaction since the start date.
* ``manual`` – progress is the amount already saved plus contributions the user logs.

All figures are computed from stored data; nothing is estimated except the
projection, which extends the average pace so far.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 30.4375

STATUS_LABELS = {
    "achieved": "Achieved",
    "on_track": "On track",
    "behind": "Behind plan",
    "no_progress": "No progress yet",
    "overdue": "Past target date",
    "not_started": "Starts later",
}


@dataclass
class GoalProgress:
    id: int
    name: str
    mode: str
    target: float
    initial: float
    saved: float
    remaining: float
    pct: float                       # saved / target, 0..1 (capped)
    start_date: pd.Timestamp
    target_date: pd.Timestamp
    as_of: pd.Timestamp
    months_left: float
    required_monthly: float          # needed per month from now to hit the target on time
    avg_monthly: float               # pace so far (saved since start / months elapsed)
    expected_now: float              # where a straight-line plan would be today
    vs_plan: float                   # saved − expected_now (positive = ahead)
    projected_date: pd.Timestamp | None
    status: str
    history: pd.DataFrame            # month-end cumulative saved (columns: date, saved)

    @property
    def status_label(self) -> str:
        return STATUS_LABELS[self.status]


def _months(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (b - a).days / DAYS_PER_MONTH


def _flows(goal: pd.Series, df: pd.DataFrame, contributions: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Dated amounts that count towards the goal (date, amount)."""
    start = pd.Timestamp(goal["start_date"]).normalize()
    if goal["mode"] == "auto":
        if df is None or df.empty:
            return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "amount": pd.Series(dtype=float)})
        d = df[(df["date"] >= start) & (df["date"] <= as_of)]
        signed = np.where(d["type"] == "income", d["amount"], -d["amount"])
        return pd.DataFrame({"date": d["date"].values, "amount": signed})
    c = contributions
    if c is None or c.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "amount": pd.Series(dtype=float)})
    c = c[(c["goal_id"] == goal["id"]) & (c["date"] <= as_of)]
    return pd.DataFrame({"date": c["date"].values, "amount": c["amount"].astype(float).values})


def goal_progress(goal: pd.Series, df: pd.DataFrame | None, contributions: pd.DataFrame | None = None,
                  today: pd.Timestamp | None = None) -> GoalProgress:
    """Progress of one goal row (as returned by ``Repository.get_goals``)."""
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    start = pd.Timestamp(goal["start_date"]).normalize()
    target_date = pd.Timestamp(goal["target_date"]).normalize()
    target, initial = float(goal["target_amount"]), float(goal["initial_amount"])

    # Automatic goals can only know about money up to the last imported transaction.
    as_of = today
    if goal["mode"] == "auto" and df is not None and not df.empty:
        as_of = min(today, df["date"].max().normalize())
    flows = _flows(goal, df, contributions, as_of)
    saved = max(initial + float(flows["amount"].sum()), 0.0)
    remaining = max(target - saved, 0.0)
    pct = min(saved / target, 1.0) if target else 0.0

    elapsed = max(_months(start, as_of), 0.0)
    total = max(_months(start, target_date), 1e-9)
    months_left = max(_months(as_of, target_date), 0.0)
    avg_monthly = (saved - initial) / elapsed if elapsed >= 0.5 else 0.0
    required = remaining / months_left if months_left >= 1 else remaining
    expected_now = initial + (target - initial) * min(elapsed / total, 1.0)

    projected = None
    if remaining == 0:
        projected = as_of
    elif avg_monthly > 0:
        projected = as_of + pd.Timedelta(days=float(remaining / avg_monthly * DAYS_PER_MONTH))

    if saved >= target:
        status = "achieved"
    elif as_of < start:
        status = "not_started"
    elif as_of > target_date:
        status = "overdue"
    elif projected is None:
        status = "no_progress"
    elif projected <= target_date:
        status = "on_track"
    else:
        status = "behind"

    # Month-end cumulative balance for the progress chart.
    if as_of >= start:
        ends = pd.date_range(start, as_of, freq="ME").append(pd.DatetimeIndex([as_of])).unique()
        f = flows.sort_values("date")
        cum = [max(initial + float(f.loc[f["date"] <= e, "amount"].sum()), 0.0) for e in ends]
        history = pd.DataFrame({"date": [start, *ends], "saved": [initial, *cum]}).drop_duplicates("date", keep="last")
    else:
        history = pd.DataFrame({"date": [start], "saved": [initial]})

    return GoalProgress(
        id=int(goal["id"]), name=str(goal["name"]), mode=str(goal["mode"]), target=target, initial=initial,
        saved=saved, remaining=remaining, pct=pct, start_date=start, target_date=target_date, as_of=as_of,
        months_left=months_left, required_monthly=required, avg_monthly=avg_monthly, expected_now=expected_now,
        vs_plan=saved - expected_now, projected_date=projected, status=status, history=history)


def all_progress(goals: pd.DataFrame, df: pd.DataFrame | None, contributions: pd.DataFrame | None = None,
                 today: pd.Timestamp | None = None) -> list[GoalProgress]:
    return [goal_progress(g, df, contributions, today) for _, g in goals.iterrows()]


def summary_sentence(p: GoalProgress, money) -> str:
    """Plain-language status, e.g. 'Saved PKR 120,000 of PKR 500,000 (24%). PKR 380,000 to go.'"""
    s = f"Saved {money(p.saved)} of {money(p.target)} ({p.pct:.0%})."
    if p.status == "achieved":
        return s + " Goal reached."
    s += f" {money(p.remaining)} to go"
    if p.status == "overdue":
        return s + f"; the target date ({p.target_date:%d %b %Y}) has passed."
    if p.months_left >= 1:
        s += f": about {money(p.required_monthly)} a month until {p.target_date:%b %Y}"
    s += "."
    if p.status == "on_track" and p.projected_date is not None:
        s += f" At your current pace you reach it around {p.projected_date:%b %Y}."
    elif p.status == "behind" and p.projected_date is not None:
        s += (f" At your current pace ({money(p.avg_monthly)}/month) you would reach it around "
              f"{p.projected_date:%b %Y}, after the target date.")
    elif p.status == "no_progress":
        s += " Savings since the start date are not positive yet."
    return s
