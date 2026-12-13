"""Rule-based smart insights computed from the user's own data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import analytics as an
from . import config

SEVERITY_ORDER = {"alert": 0, "warning": 1, "info": 2, "positive": 3}


@dataclass
class Insight:
    severity: str           # alert | warning | info | positive
    title: str
    detail: str
    topic: str              # trend | category | savings | anomaly | habit | budget | subscription
    value: float | None = None
    data: dict = field(default_factory=dict)


def _fmt(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def _comparison_months(df: pd.DataFrame) -> tuple[pd.Period, pd.Period] | None:
    cm = an.complete_months(df)
    if len(cm) >= 2:
        return cm[-2], cm[-1]
    return None


def category_change_insights(df: pd.DataFrame, cur: str, min_pct: float = 0.20,
                             min_abs: float | None = None) -> list[Insight]:
    pair = _comparison_months(df)
    if not pair:
        return []
    prev, last = pair
    exp = an.expenses(df)
    m = exp["date"].dt.to_period("M")
    p = exp[m == prev].groupby("category")["amount"].sum()
    c = exp[m == last].groupby("category")["amount"].sum()
    total_last = float(c.sum())
    threshold = min_abs if min_abs is not None else max(0.03 * total_last, 1000.0)
    out = []
    for cat in sorted(set(p.index) | set(c.index)):
        pv, cv = float(p.get(cat, 0.0)), float(c.get(cat, 0.0))
        if pv <= 0 or abs(cv - pv) < threshold:
            continue
        pct = (cv - pv) / pv
        if abs(pct) < min_pct:
            continue
        up = pct > 0
        out.append(Insight(
            severity="warning" if up else "positive",
            title=f"{cat} spending {'increased' if up else 'decreased'} by {abs(pct):.0%}",
            detail=f"{cat}: {_fmt(pv, cur)} in {prev.strftime('%b %Y')} → {_fmt(cv, cur)} in "
                   f"{last.strftime('%b %Y')} ({'+' if up else '−'}{_fmt(abs(cv - pv), cur)}).",
            topic="category", value=pct, data={"category": cat, "previous": pv, "current": cv}))
    out.sort(key=lambda i: -abs(i.data["current"] - i.data["previous"]))
    return out[:4]


def top_category_insight(df: pd.DataFrame, cur: str) -> list[Insight]:
    cb = an.category_breakdown(df)
    if cb.empty:
        return []
    top = cb.iloc[0]
    return [Insight("info", f"{top['category']} is your highest expense",
                    f"{_fmt(top['amount'], cur)} across {int(top['transactions'])} transactions – "
                    f"{top['share']:.0%} of all spending in this period.",
                    "category", float(top["share"]), {"category": top["category"]})]


def trend_insight(df: pd.DataFrame, cur: str, min_months: int = 4) -> list[Insight]:
    """Linear trend of monthly expenses with an OLS significance test."""
    import statsmodels.api as sm

    s = an.monthly_expense_series(df)
    s = s.iloc[-12:]
    if len(s) < min_months or s.mean() <= 0:
        return []
    X = sm.add_constant(np.arange(len(s), dtype=float))
    fit = sm.OLS(s.values, X).fit()
    slope, p = float(fit.params[1]), float(fit.pvalues[1])
    rel = slope / s.mean()
    span = f"{s.index[0].strftime('%b %Y')}–{s.index[-1].strftime('%b %Y')}"
    if p < 0.10 and abs(rel) >= 0.01:
        up = slope > 0
        return [Insight(
            "warning" if up else "positive",
            f"Your monthly expenditure is {'increasing' if up else 'decreasing'}",
            f"Over {len(s)} complete months ({span}) spending {'rose' if up else 'fell'} by about "
            f"{_fmt(abs(slope), cur)} per month ({abs(rel):.1%} of the average month; "
            f"trend p-value {p:.3f}).",
            "trend", rel, {"slope": slope, "p_value": p})]
    return [Insight("info", "Your monthly expenditure is broadly stable",
                    f"No statistically significant trend across {len(s)} complete months ({span}); "
                    f"average {_fmt(s.mean(), cur)} per month.", "trend", rel,
                    {"slope": slope, "p_value": p})]


def savings_insight(df: pd.DataFrame, cur: str) -> list[Insight]:
    k = an.compute_kpis(df)
    if k.savings_rate is None:
        return [Insight("info", "No income recorded in this period",
                        "Savings rate cannot be calculated without income transactions.", "savings")]
    r = k.savings_rate
    if r < 0:
        return [Insight("alert", "You spent more than you earned",
                        f"Expenses exceeded income by {_fmt(-k.balance, cur)} (savings rate {r:.0%}).",
                        "savings", r)]
    if r < 0.10:
        return [Insight("warning", f"Low savings rate: {r:.0%}",
                        f"You kept {_fmt(k.balance, cur)} of {_fmt(k.total_income, cur)} income. "
                        "A common guideline is to save at least 10–20%.", "savings", r)]
    if r >= 0.20:
        return [Insight("positive", f"Healthy savings rate: {r:.0%}",
                        f"You kept {_fmt(k.balance, cur)} of {_fmt(k.total_income, cur)} income.",
                        "savings", r)]
    return [Insight("info", f"Savings rate: {r:.0%}",
                    f"You kept {_fmt(k.balance, cur)} of {_fmt(k.total_income, cur)} income.", "savings", r)]


def weekend_insight(df: pd.DataFrame, cur: str) -> list[Insight]:
    ww = an.weekday_weekend(df)
    if not ww or ww.get("weekend_vs_weekday_pct") is None or ww["weekend_days"] < 4:
        return []
    pct = ww["weekend_vs_weekday_pct"]
    if abs(pct) < 0.15:
        return []
    more = pct > 0
    return [Insight("info", f"You spend {abs(pct):.0%} {'more' if more else 'less'} per day on weekends",
                    f"Average daily spend: weekends {_fmt(ww['weekend_avg_daily'], cur)} vs weekdays "
                    f"{_fmt(ww['weekday_avg_daily'], cur)}.", "habit", pct)]


def subscription_insight(df: pd.DataFrame, cur: str) -> list[Insight]:
    exp = an.expenses(df)
    subs = exp[exp["category"] == "Subscriptions"]
    if subs.empty:
        return []
    months = max(exp["date"].dt.to_period("M").nunique(), 1)
    n = subs["description"].str.lower().str.replace(r"\d+", "", regex=True).str.strip().nunique()
    monthly = subs["amount"].sum() / months
    return [Insight("info", f"Subscriptions cost about {_fmt(monthly, cur)} per month",
                    f"{n} distinct subscription descriptions, {_fmt(monthly * 12, cur)} per year at "
                    "the current rate. Review services you no longer use.", "subscription", monthly)]


def anomaly_insight(anomalies: pd.DataFrame | None, cur: str) -> list[Insight]:
    if anomalies is None or anomalies.empty:
        return []
    flagged = anomalies[anomalies["is_anomaly"]]
    if flagged.empty:
        return [Insight("positive", "No unusual transactions detected",
                        "All expenses are consistent with your normal spending.", "anomaly", 0)]
    top = flagged.iloc[0]
    return [Insight("alert", f"You have {len(flagged)} unusual transaction{'s' if len(flagged) != 1 else ''}",
                    f"Most unusual: {top['description']} – {_fmt(top['amount'], cur)} on "
                    f"{top['date']:%d %b %Y}. These are statistical outliers to review, not confirmed fraud.",
                    "anomaly", float(len(flagged)))]


def budget_insights(util: pd.DataFrame | None, cur: str) -> list[Insight]:
    if util is None or util.empty:
        return []
    out = []
    for _, r in util.iterrows():
        if r["status"] == "Exceeded":
            out.append(Insight("alert", f"{r['budget']} exceeded",
                               f"Spent {_fmt(r['spent'], cur)} of {_fmt(r['limit'], cur)} "
                               f"({r['utilization']:.0%}).", "budget", float(r["utilization"])))
        elif util.attrs.get("in_progress") and r["projected_status"] == "Exceeded":
            out.append(Insight("warning", f"{r['budget']} on pace to exceed",
                               f"Projected month-end spend {_fmt(r['projected'], cur)} vs limit "
                               f"{_fmt(r['limit'], cur)}.", "budget", float(r["projected"] / r["limit"])))
    return out


def goal_insights(progress: list | None, cur: str) -> list[Insight]:
    """One insight per savings goal (from ``goals.all_progress``)."""
    out = []
    for g in progress or []:
        done = f"{_fmt(g.saved, cur)} of {_fmt(g.target, cur)} saved ({g.pct:.0%})"
        if g.status == "achieved":
            out.append(Insight("positive", f"Goal reached: {g.name}", done + ".", "goal", g.pct))
        elif g.status == "overdue":
            out.append(Insight("alert", f"{g.name}: target date passed",
                               f"{done}; {_fmt(g.remaining, cur)} still to save.", "goal", g.pct))
        elif g.status == "behind":
            out.append(Insight("warning", f"{g.name} is behind plan",
                               f"{done}. You need about {_fmt(g.required_monthly, cur)} a month to finish by "
                               f"{g.target_date:%b %Y}; your pace so far is {_fmt(g.avg_monthly, cur)} a month.",
                               "goal", g.pct))
        elif g.status == "no_progress":
            out.append(Insight("warning", f"{g.name}: no progress yet",
                               f"{done}. You need about {_fmt(g.required_monthly, cur)} a month to finish by "
                               f"{g.target_date:%b %Y}.", "goal", g.pct))
        elif g.status == "on_track":
            out.append(Insight("positive", f"{g.name} is on track",
                               f"{done}; {_fmt(g.remaining, cur)} to go. At your pace you finish around "
                               f"{g.projected_date:%b %Y}.", "goal", g.pct))
    return out


def generate_insights(df: pd.DataFrame, currency: str = config.DEFAULT_CURRENCY,
                      anomalies: pd.DataFrame | None = None,
                      budget_util: pd.DataFrame | None = None,
                      goals: list | None = None) -> list[Insight]:
    if df.empty:
        return []
    items: list[Insight] = []
    for fn in (trend_insight, category_change_insights, top_category_insight, savings_insight,
               weekend_insight, subscription_insight):
        try:
            items.extend(fn(df, currency))
        except Exception:  # one failing rule must never break the page
            continue
    items.extend(anomaly_insight(anomalies, currency))
    items.extend(budget_insights(budget_util, currency))
    items.extend(goal_insights(goals, currency))
    return sorted(items, key=lambda i: SEVERITY_ORDER.get(i.severity, 9))
