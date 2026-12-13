"""Descriptive analytics on a transactions DataFrame.

Every function takes the canonical frame (columns: date, description, amount,
type, category) and computes from the data – nothing is hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def expenses(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["type"] == "expense"]


def income(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["type"] == "income"]


def filter_period(df: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    out = df
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["date"] <= pd.Timestamp(end)]
    return out


def period_days(df: pd.DataFrame, start=None, end=None) -> int:
    """Number of calendar days in the analysed period (inclusive)."""
    if df.empty and (start is None or end is None):
        return 0
    s = pd.Timestamp(start) if start is not None else df["date"].min()
    e = pd.Timestamp(end) if end is not None else df["date"].max()
    return max(int((e.normalize() - s.normalize()).days) + 1, 1)


@dataclass
class KPIs:
    total_income: float
    total_expenses: float
    balance: float
    savings_rate: float | None       # fraction, None when no income
    avg_daily_spend: float
    top_category: str | None
    top_category_amount: float
    top_category_share: float | None
    n_transactions: int
    days: int


def compute_kpis(df: pd.DataFrame, start=None, end=None) -> KPIs:
    inc = float(income(df)["amount"].sum())
    exp_df = expenses(df)
    exp = float(exp_df["amount"].sum())
    days = period_days(df, start, end)
    by_cat = exp_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    top = by_cat.index[0] if len(by_cat) else None
    top_amt = float(by_cat.iloc[0]) if len(by_cat) else 0.0
    return KPIs(
        total_income=inc,
        total_expenses=exp,
        balance=inc - exp,
        savings_rate=(inc - exp) / inc if inc > 0 else None,
        avg_daily_spend=exp / days if days else 0.0,
        top_category=top,
        top_category_amount=top_amt,
        top_category_share=top_amt / exp if exp > 0 else None,
        n_transactions=len(df),
        days=days,
    )


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Income, expenses, net and savings rate per calendar month."""
    if df.empty:
        return pd.DataFrame(columns=["month", "income", "expenses", "net", "savings_rate", "transactions"])
    m = df.assign(month=df["date"].dt.to_period("M"))
    piv = m.pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0.0)
    out = pd.DataFrame(index=pd.period_range(m["month"].min(), m["month"].max(), freq="M"))
    out["income"] = piv.get("income", pd.Series(dtype=float)).reindex(out.index, fill_value=0.0)
    out["expenses"] = piv.get("expense", pd.Series(dtype=float)).reindex(out.index, fill_value=0.0)
    out["income"] = out["income"].fillna(0.0)
    out["expenses"] = out["expenses"].fillna(0.0)
    out["net"] = out["income"] - out["expenses"]
    out["savings_rate"] = np.where(out["income"] > 0, out["net"] / out["income"].replace(0, np.nan), np.nan)
    out["transactions"] = m.groupby("month").size().reindex(out.index, fill_value=0)
    out.index.name = "month"
    return out.reset_index()


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame(columns=["category", "amount", "share", "transactions", "avg_transaction"])
    g = exp.groupby("category")["amount"].agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
    total = g["sum"].sum()
    return pd.DataFrame({
        "category": g.index,
        "amount": g["sum"].values,
        "share": (g["sum"] / total).values,
        "transactions": g["count"].values,
        "avg_transaction": g["mean"].values,
    })


def category_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot: rows = category, columns = month (Period), values = spend."""
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame()
    piv = exp.assign(month=exp["date"].dt.to_period("M")).pivot_table(
        index="category", columns="month", values="amount", aggfunc="sum", fill_value=0.0)
    full = pd.period_range(df["date"].min().to_period("M"), df["date"].max().to_period("M"), freq="M")
    piv = piv.reindex(columns=full, fill_value=0.0)
    return piv.loc[piv.sum(axis=1).sort_values(ascending=False).index]


def month_over_month(df: pd.DataFrame) -> pd.DataFrame:
    """Per-category spend in the last two months with absolute and % change."""
    piv = category_by_month(df)
    if piv.shape[1] < 2:
        return pd.DataFrame(columns=["category", "previous", "current", "change", "pct_change"])
    prev, cur = piv.columns[-2], piv.columns[-1]
    out = pd.DataFrame({"category": piv.index, "previous": piv[prev].values, "current": piv[cur].values})
    out["change"] = out["current"] - out["previous"]
    out["pct_change"] = np.where(out["previous"] > 0, out["change"] / out["previous"].replace(0, np.nan), np.nan)
    out.attrs["previous_month"], out.attrs["current_month"] = str(prev), str(cur)
    return out.sort_values("change", key=np.abs, ascending=False).reset_index(drop=True)


def descriptive_stats(df: pd.DataFrame) -> dict:
    """Descriptive statistics of individual expense amounts."""
    a = expenses(df)["amount"]
    if a.empty:
        return {}
    return {
        "count": int(a.count()),
        "total": float(a.sum()),
        "mean": float(a.mean()),
        "median": float(a.median()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "p25": float(a.quantile(0.25)),
        "p75": float(a.quantile(0.75)),
        "p90": float(a.quantile(0.90)),
        "max": float(a.max()),
        "iqr": float(a.quantile(0.75) - a.quantile(0.25)),
        "skewness": float(a.skew()) if len(a) > 2 else 0.0,
        "cv": float(a.std(ddof=1) / a.mean()) if len(a) > 1 and a.mean() > 0 else 0.0,
    }


def daily_spend(df: pd.DataFrame, start=None, end=None) -> pd.Series:
    """Expense total per calendar day, including zero-spend days."""
    exp = expenses(df)
    s = pd.Timestamp(start) if start is not None else (df["date"].min() if not df.empty else None)
    e = pd.Timestamp(end) if end is not None else (df["date"].max() if not df.empty else None)
    if s is None or e is None:
        return pd.Series(dtype=float)
    idx = pd.date_range(s.normalize(), e.normalize(), freq="D")
    return exp.groupby(exp["date"].dt.normalize())["amount"].sum().reindex(idx, fill_value=0.0)


def weekday_pattern(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Average spend per calendar weekday (zero-spend days count)."""
    d = daily_spend(df, start, end)
    if d.empty:
        return pd.DataFrame(columns=["weekday", "avg_spend", "total", "days"])
    g = d.groupby(d.index.dayofweek).agg(["mean", "sum", "count"])
    return pd.DataFrame({
        "weekday": [WEEKDAYS[i] for i in g.index],
        "avg_spend": g["mean"].values,
        "total": g["sum"].values,
        "days": g["count"].values,
    })


def weekday_weekend(df: pd.DataFrame, start=None, end=None) -> dict:
    """Weekday vs weekend comparison (Sat/Sun are weekend)."""
    d = daily_spend(df, start, end)
    exp = expenses(df)
    if d.empty:
        return {}
    wk = d.index.dayofweek >= 5
    exp_wk = exp["date"].dt.dayofweek >= 5
    res = {
        "weekday_avg_daily": float(d[~wk].mean()) if (~wk).any() else 0.0,
        "weekend_avg_daily": float(d[wk].mean()) if wk.any() else 0.0,
        "weekday_total": float(d[~wk].sum()),
        "weekend_total": float(d[wk].sum()),
        "weekday_avg_txn": float(exp.loc[~exp_wk, "amount"].mean()) if (~exp_wk).any() else 0.0,
        "weekend_avg_txn": float(exp.loc[exp_wk, "amount"].mean()) if exp_wk.any() else 0.0,
        "weekday_days": int((~wk).sum()),
        "weekend_days": int(wk.sum()),
    }
    base = res["weekday_avg_daily"]
    res["weekend_vs_weekday_pct"] = (res["weekend_avg_daily"] - base) / base if base > 0 else None
    return res


def day_of_month_pattern(df: pd.DataFrame) -> pd.DataFrame:
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame(columns=["day", "total", "avg_per_month"])
    months = max(exp["date"].dt.to_period("M").nunique(), 1)
    g = exp.groupby(exp["date"].dt.day)["amount"].sum().reindex(range(1, 32), fill_value=0.0)
    return pd.DataFrame({"day": g.index, "total": g.values, "avg_per_month": g.values / months})


def top_merchants(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame(columns=["description", "category", "total", "transactions"])
    g = exp.groupby("description").agg(total=("amount", "sum"), transactions=("amount", "size"),
                                       category=("category", "first"))
    return g.sort_values("total", ascending=False).head(n).reset_index()[
        ["description", "category", "total", "transactions"]]


def complete_months(df: pd.DataFrame, tolerance_days: int = 7) -> pd.PeriodIndex:
    """Months fully covered by the data.

    The first month is partial if data starts more than ``tolerance_days``
    after the 1st; the last month is partial if data ends more than
    ``tolerance_days`` before month end (e.g. the current, ongoing month).
    """
    if df.empty:
        return pd.PeriodIndex([], freq="M")
    dmin, dmax = df["date"].min(), df["date"].max()
    months = pd.period_range(dmin.to_period("M"), dmax.to_period("M"), freq="M")
    keep = []
    for p in months:
        if p == months[0] and dmin.day > 1 + tolerance_days:
            continue
        if p == months[-1] and (p.days_in_month - dmax.day) > tolerance_days:
            continue
        keep.append(p)
    return pd.PeriodIndex(keep, freq="M")


def monthly_expense_series(df: pd.DataFrame, category: str | None = None,
                           only_complete: bool = True) -> pd.Series:
    """Monthly expense totals indexed by Period('M') (zero-filled)."""
    exp = expenses(df)
    if category:
        exp = exp[exp["category"] == category]
    months = complete_months(df) if only_complete else (
        pd.period_range(df["date"].min().to_period("M"), df["date"].max().to_period("M"), freq="M")
        if not df.empty else pd.PeriodIndex([], freq="M"))
    s = exp.groupby(exp["date"].dt.to_period("M"))["amount"].sum()
    return s.reindex(months, fill_value=0.0).astype(float)


# ---------------------------------------------------------------------------
# Extra views used by the "More charts" tab and the dashboard
# ---------------------------------------------------------------------------
def cumulative_month_spend(df: pd.DataFrame, month: pd.Period | None = None, lookback: int = 6) -> pd.DataFrame:
    """Cumulative spend by day of month: the chosen month vs the average of earlier months.

    Columns: day, current (NaN after the last day with data), typical (average of up to
    ``lookback`` earlier complete months). Empty when there are no expenses.
    """
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame(columns=["day", "current", "typical"])
    per = exp["date"].dt.to_period("M")
    month = month or per.max()
    days = pd.Series(range(1, 32), name="day")

    def cum(m: pd.Period) -> pd.Series:
        d = exp[per == m]
        by_day = d.groupby(d["date"].dt.day)["amount"].sum().reindex(days, fill_value=0.0)
        return by_day.cumsum()

    current = cum(month)
    cur_rows = exp[per == month]
    last_day = int(cur_rows["date"].dt.day.max()) if not cur_rows.empty else 0
    if month.days_in_month > last_day:   # in-progress month: stop the line at the last day with data
        current = current.where(days.values <= last_day)
    current = current.where(days.values <= month.days_in_month)
    complete = set(complete_months(df))
    earlier = [m for m in sorted(per.unique()) if m < month and m in complete][-lookback:]
    typical = (pd.concat([cum(m) for m in earlier], axis=1).mean(axis=1) if earlier
               else pd.Series(float("nan"), index=days))
    out = pd.DataFrame({"day": days.values, "current": current.values, "typical": typical.values})
    out.attrs.update(month=str(month), months_compared=len(earlier))
    return out


def merchant_tree(df: pd.DataFrame, per_category: int = 6) -> pd.DataFrame:
    """Category → top merchants (rest grouped as "Other merchants"), for a treemap."""
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame(columns=["category", "merchant", "amount"])
    from .categorizer import normalize_description

    e = exp.assign(merchant=exp["description"].map(normalize_description).str.title().str[:28])
    g = e.groupby(["category", "merchant"])["amount"].sum().reset_index()
    g["rank"] = g.groupby("category")["amount"].rank(ascending=False, method="first")
    g.loc[g["rank"] > per_category, "merchant"] = "Other merchants"
    return g.groupby(["category", "merchant"], as_index=False)["amount"].sum()


def money_flow(df: pd.DataFrame, max_categories: int = 8) -> pd.DataFrame:
    """Income → spending by category → what is left, as waterfall steps (label, amount, kind)."""
    inc = float(income(df)["amount"].sum())
    cb = category_breakdown(df)
    rows = [("Income", inc, "absolute")]
    if not cb.empty:
        top, rest = cb.head(max_categories), cb.iloc[max_categories:]
        rows += [(c, -float(a), "relative") for c, a in zip(top["category"], top["amount"])]
        if not rest.empty:
            rows.append(("Other categories", -float(rest["amount"].sum()), "relative"))
    rows.append(("Left over", inc - float(cb["amount"].sum()) if not cb.empty else inc, "total"))
    return pd.DataFrame(rows, columns=["label", "amount", "kind"])


def monthly_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Per month: number of expense transactions and average expense size."""
    exp = expenses(df)
    if exp.empty:
        return pd.DataFrame(columns=["month", "transactions", "avg_amount"])
    g = exp.groupby(exp["date"].dt.to_period("M"))["amount"]
    out = pd.DataFrame({"transactions": g.size(), "avg_amount": g.mean()})
    out.index = out.index.to_timestamp()
    return out.rename_axis("month").reset_index()
