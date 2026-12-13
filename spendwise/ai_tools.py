"""Data tools the AI analyst can call to explore the user's transactions.

Each tool is a plain pandas computation returning compact JSON. The model
decides which tools to call, so it can look for patterns that the fixed
rule-based insights do not cover. Results are capped in size, and every call
is recorded so the UI can show exactly what data the AI saw.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from . import analytics as an
from . import config
from .categorizer import normalize_description

MAX_ROWS = 40
WEEKDAYS = an.WEEKDAYS


def _r(v: Any) -> Any:
    """Round numbers for compact, readable tool output."""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), 0) if abs(v) >= 100 else round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _r(v) for k, v in row.items()} for row in df.to_dict("records")]


class ToolError(ValueError):
    pass


TOOL_SCHEMAS: list[dict] = [
    {"type": "function", "function": {
        "name": "get_overview",
        "description": "Period covered, total income/expenses, savings rate, monthly totals and spend per category.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "spend_breakdown",
        "description": ("Totals grouped by a dimension. group_by: category | month | merchant | weekday | "
                        "day_of_month | category_month. Optional filters narrow the rows first."),
        "parameters": {"type": "object", "properties": {
            "group_by": {"type": "string", "enum": ["category", "month", "merchant", "weekday",
                                                   "day_of_month", "category_month"]},
            "category": {"type": "string", "description": "Only this category"},
            "month": {"type": "string", "description": "Only this month, YYYY-MM"},
            "type": {"type": "string", "enum": ["expense", "income"], "description": "Default expense"},
            "top_n": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS},
        }, "required": ["group_by"]}}},
    {"type": "function", "function": {
        "name": "find_transactions",
        "description": "List individual transactions matching filters (max 30 rows).",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string"},
            "merchant_contains": {"type": "string", "description": "Case-insensitive text in the description"},
            "month": {"type": "string", "description": "YYYY-MM"},
            "min_amount": {"type": "number"},
            "max_amount": {"type": "number"},
            "type": {"type": "string", "enum": ["expense", "income"]},
            "sort": {"type": "string", "enum": ["amount_desc", "amount_asc", "date_desc", "date_asc"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 30},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "recurring_payments",
        "description": ("Merchants charged in several different months: typical amount, months seen, whether the "
                        "amount is fixed, and first vs latest amount (detects price increases)."),
        "parameters": {"type": "object", "properties": {
            "min_months": {"type": "integer", "minimum": 2, "maximum": 24}}, "required": []}}},
    {"type": "function", "function": {
        "name": "merchant_history",
        "description": "Month-by-month spend and transaction count for merchants whose description contains the text.",
        "parameters": {"type": "object", "properties": {
            "merchant": {"type": "string"}}, "required": ["merchant"]}}},
    {"type": "function", "function": {
        "name": "compare_months",
        "description": "Per-category spend in two months (YYYY-MM) with the change between them.",
        "parameters": {"type": "object", "properties": {
            "month_a": {"type": "string"}, "month_b": {"type": "string"}}, "required": ["month_a", "month_b"]}}},
    {"type": "function", "function": {
        "name": "unusual_transactions",
        "description": "Transactions flagged as statistically unusual by the Isolation Forest model, with reasons.",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": []}}},
    {"type": "function", "function": {
        "name": "budget_status",
        "description": "Budget limits vs actual spend for a month (YYYY-MM, default latest month).",
        "parameters": {"type": "object", "properties": {"month": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {
        "name": "goal_status",
        "description": ("The user's savings goals: target, amount saved, amount still to save, percent done, "
                        "amount needed per month, current monthly pace, projected completion and status."),
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}


class DataToolbox:
    def __init__(self, df: pd.DataFrame, currency: str = config.DEFAULT_CURRENCY,
                 budgets: dict[str, float] | None = None, anomalies: pd.DataFrame | None = None,
                 goals: list | None = None):
        self.df = df.copy()
        self.df["merchant"] = self.df["description"].map(normalize_description)
        self.df["month"] = self.df["date"].dt.to_period("M").astype(str)
        self.currency = currency
        self.budgets = budgets or {}
        self.anomalies = anomalies
        self.goals = goals or []
        self.calls: list[dict] = []

    # ------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict | str | None) -> str:
        """Run a tool; always returns a JSON string (errors included) for the model."""
        try:
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            args = args or {}
            if not isinstance(args, dict):
                raise ToolError("arguments must be a JSON object")
            if name not in TOOL_NAMES:
                raise ToolError(f"unknown tool '{name}'")
            result = getattr(self, f"_t_{name}")(**args)
            out = {"currency": self.currency, "result": result}
        except TypeError as exc:
            out = {"error": f"invalid arguments: {exc}"}
        except (ToolError, ValueError, json.JSONDecodeError) as exc:
            out = {"error": str(exc)}
        text = json.dumps(out, default=str, ensure_ascii=False)
        self.calls.append({"tool": name, "args": args, "result": text})
        return text

    # ------------------------------------------------------------ helpers
    def _filter(self, category=None, month=None, type="expense", merchant_contains=None,
                min_amount=None, max_amount=None) -> pd.DataFrame:
        d = self.df
        if type:
            if type not in ("expense", "income"):
                raise ToolError("type must be 'expense' or 'income'")
            d = d[d["type"] == type]
        if category:
            match = [c for c in config.ALL_CATEGORIES if c.lower() == str(category).lower()]
            if not match:
                raise ToolError(f"unknown category '{category}'. Valid: {', '.join(config.ALL_CATEGORIES)}")
            d = d[d["category"] == match[0]]
        if month:
            self._check_month(month)
            d = d[d["month"] == month]
        if merchant_contains:
            d = d[d["description"].str.contains(str(merchant_contains), case=False, regex=False)]
        if min_amount is not None:
            d = d[d["amount"] >= float(min_amount)]
        if max_amount is not None:
            d = d[d["amount"] <= float(max_amount)]
        return d

    @staticmethod
    def _check_month(m: str) -> None:
        try:
            pd.Period(m, "M")
        except Exception as exc:
            raise ToolError(f"month must be YYYY-MM, got '{m}'") from exc

    def _display_name(self, merchants: pd.Series) -> dict:
        d = self.df[self.df["merchant"].isin(merchants)]
        return d.groupby("merchant")["description"].agg(lambda s: s.mode().iloc[0]).to_dict()

    # ------------------------------------------------------------ tools
    def _t_get_overview(self) -> dict:
        k = an.compute_kpis(self.df)
        ms = an.monthly_summary(self.df)
        cb = an.category_breakdown(self.df)
        return {
            "period": f"{self.df['date'].min():%Y-%m-%d} to {self.df['date'].max():%Y-%m-%d}",
            "transactions": k.n_transactions,
            "total_income": _r(k.total_income), "total_expenses": _r(k.total_expenses),
            "savings_rate": _r(k.savings_rate), "avg_daily_spend": _r(k.avg_daily_spend),
            "complete_months": [str(p) for p in an.complete_months(self.df)],
            "monthly": _records(ms.assign(month=ms["month"].astype(str))[["month", "income", "expenses", "net"]]),
            "by_category": _records(cb[["category", "amount", "share", "transactions"]]),
        }

    def _t_spend_breakdown(self, group_by: str, category=None, month=None, type="expense", top_n=15) -> list:
        d = self._filter(category=category, month=month, type=type)
        if d.empty:
            return []
        top_n = max(1, min(int(top_n), MAX_ROWS))
        if group_by == "category":
            key = d["category"]
        elif group_by == "month":
            key = d["month"]
        elif group_by == "merchant":
            key = d["merchant"]
        elif group_by == "weekday":
            key = d["date"].dt.dayofweek.map(lambda i: WEEKDAYS[i])
        elif group_by == "day_of_month":
            key = d["date"].dt.day
        elif group_by == "category_month":
            key = d["category"] + " | " + d["month"]
        else:
            raise ToolError("group_by must be one of category, month, merchant, weekday, day_of_month, "
                            "category_month")
        g = d.groupby(key)["amount"].agg(total="sum", count="size", average="mean").reset_index()
        g = g.rename(columns={g.columns[0]: group_by})
        if group_by == "merchant":
            names = self._display_name(g["merchant"])
            g["merchant"] = g["merchant"].map(lambda m: names.get(m, m))
        if group_by in ("month", "day_of_month", "category_month"):
            g = g.sort_values(group_by)
        elif group_by == "weekday":
            g = g.set_index("weekday").reindex([w for w in WEEKDAYS if w in set(g["weekday"])]).reset_index()
        else:
            g = g.sort_values("total", ascending=False)
        return _records(g.head(top_n if group_by in ("merchant", "category_month", "category") else MAX_ROWS))

    def _t_find_transactions(self, category=None, merchant_contains=None, month=None, min_amount=None,
                             max_amount=None, type=None, sort="amount_desc", limit=15) -> dict:
        d = self._filter(category=category, month=month, type=type, merchant_contains=merchant_contains,
                         min_amount=min_amount, max_amount=max_amount)
        col, asc = {"amount_desc": ("amount", False), "amount_asc": ("amount", True),
                    "date_desc": ("date", False), "date_asc": ("date", True)}.get(sort, ("amount", False))
        limit = max(1, min(int(limit), 30))
        rows = d.sort_values(col, ascending=asc).head(limit)
        rows = rows.assign(date=rows["date"].dt.strftime("%Y-%m-%d"))
        return {"matches": len(d), "total_of_matches": _r(d["amount"].sum()),
                "rows": _records(rows[["date", "description", "amount", "type", "category"]])}

    def _t_recurring_payments(self, min_months=3) -> list:
        exp = self.df[self.df["type"] == "expense"]
        if exp.empty:
            return []
        out = []
        for merchant, g in exp.groupby("merchant"):
            months = g["month"].nunique()
            if months < int(min_months):
                continue
            g = g.sort_values("date")
            per_month = g.groupby("month")["amount"].sum()
            amounts = g["amount"]
            cv = float(amounts.std(ddof=0) / amounts.mean()) if amounts.mean() > 0 else 0.0
            out.append({
                "merchant": g["description"].mode().iloc[0],
                "category": g["category"].mode().iloc[0],
                "months_seen": months,
                "transactions": len(g),
                "avg_per_month": _r(per_month.mean()),
                "typical_amount": _r(amounts.median()),
                "fixed_amount": cv < 0.05,
                "first_amount": _r(amounts.iloc[0]), "first_date": f"{g['date'].iloc[0]:%Y-%m-%d}",
                "latest_amount": _r(amounts.iloc[-1]), "latest_date": f"{g['date'].iloc[-1]:%Y-%m-%d}",
            })
        out.sort(key=lambda r: -(r["avg_per_month"] or 0))
        return out[:MAX_ROWS]

    def _t_merchant_history(self, merchant: str) -> dict:
        if not str(merchant).strip():
            raise ToolError("merchant text is required")
        d = self.df[self.df["description"].str.contains(str(merchant), case=False, regex=False)]
        if d.empty:
            return {"matches": 0, "monthly": []}
        g = d.groupby("month")["amount"].agg(total="sum", count="size").reset_index()
        return {"matches": len(d), "descriptions": d["description"].value_counts().head(5).index.tolist(),
                "category": d["category"].mode().iloc[0], "monthly": _records(g)}

    def _t_compare_months(self, month_a: str, month_b: str) -> dict:
        self._check_month(month_a)
        self._check_month(month_b)
        exp = self.df[self.df["type"] == "expense"]
        a = exp[exp["month"] == month_a].groupby("category")["amount"].sum()
        b = exp[exp["month"] == month_b].groupby("category")["amount"].sum()
        cats = sorted(set(a.index) | set(b.index))
        rows = []
        for c in cats:
            va, vb = float(a.get(c, 0.0)), float(b.get(c, 0.0))
            rows.append({"category": c, month_a: _r(va), month_b: _r(vb), "change": _r(vb - va),
                         "pct_change": _r((vb - va) / va) if va > 0 else None})
        rows.sort(key=lambda r: -abs(r["change"] or 0))
        return {"total_" + month_a: _r(a.sum()), "total_" + month_b: _r(b.sum()), "categories": rows}

    def _t_unusual_transactions(self, limit=10) -> list:
        if self.anomalies is None or self.anomalies.empty:
            return []
        f = self.anomalies[self.anomalies["is_anomaly"]].head(max(1, min(int(limit), 20)))
        f = f.assign(date=f["date"].dt.strftime("%Y-%m-%d"))
        return _records(f[["date", "description", "category", "amount", "anomaly_score", "explanation"]])

    def _t_budget_status(self, month=None) -> list:
        from .budgets import budget_utilization

        if not self.budgets:
            return []
        if month:
            self._check_month(month)
        p = pd.Period(month, "M") if month else self.df["date"].max().to_period("M")
        u = budget_utilization(self.df, self.budgets, p)
        return _records(u[["budget", "limit", "spent", "utilization", "status"]])

    def _t_goal_status(self) -> list:
        """Savings goals are computed from all transactions, not only the selected period."""
        return [{
            "goal": g.name, "status": g.status_label, "target": _r(g.target), "saved": _r(g.saved),
            "still_to_save": _r(g.remaining), "percent_done": round(g.pct * 100, 1),
            "needed_per_month": _r(g.required_monthly), "average_saved_per_month": _r(g.avg_monthly),
            "ahead_(+)_or_behind_(-)_plan": _r(g.vs_plan),
            "start_date": g.start_date.strftime("%Y-%m-%d"), "target_date": g.target_date.strftime("%Y-%m-%d"),
            "projected_completion": g.projected_date.strftime("%Y-%m-%d") if g.projected_date is not None else None,
            "tracking": "income minus expenses since start" if g.mode == "auto" else "manual contributions",
        } for g in self.goals]
