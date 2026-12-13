"""SQLite persistence.

All SQL uses parameter binding (no string interpolation of user values).
"""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    date                TEXT    NOT NULL,
    description         TEXT    NOT NULL,
    amount              REAL    NOT NULL CHECK (amount > 0),
    type                TEXT    NOT NULL CHECK (type IN ('income', 'expense')),
    category            TEXT    NOT NULL,
    category_source     TEXT    NOT NULL DEFAULT 'default',
    category_confidence REAL,
    source              TEXT    NOT NULL DEFAULT '',
    fingerprint         TEXT    NOT NULL UNIQUE,
    imported_at         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(date);
CREATE INDEX IF NOT EXISTS idx_tx_category ON transactions(category);

CREATE TABLE IF NOT EXISTS category_rules (
    pattern   TEXT PRIMARY KEY,
    category  TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS budgets (
    category TEXT PRIMARY KEY,          -- expense category or '__TOTAL__'
    monthly_limit REAL NOT NULL CHECK (monthly_limit > 0)
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS merchant_lookups (
    merchant     TEXT PRIMARY KEY,      -- normalized description
    business     TEXT NOT NULL,
    category     TEXT NOT NULL,
    confidence   REAL NOT NULL,
    looked_up_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS goals (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL,
    target_amount  REAL NOT NULL CHECK (target_amount > 0),
    target_date    TEXT NOT NULL,
    start_date     TEXT NOT NULL,
    initial_amount REAL NOT NULL DEFAULT 0 CHECK (initial_amount >= 0),
    mode           TEXT NOT NULL CHECK (mode IN ('auto', 'manual')),
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS goal_contributions (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id INTEGER NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    date    TEXT NOT NULL,
    amount  REAL NOT NULL CHECK (amount <> 0),
    note    TEXT NOT NULL DEFAULT ''
);
"""

TOTAL_BUDGET_KEY = "__TOTAL__"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprints(df: pd.DataFrame) -> list[str]:
    """Stable per-row fingerprints for de-duplication across imports.

    Identical rows inside one file get an occurrence counter, so importing the
    same statement twice adds nothing while genuinely repeated transactions in
    a single file are kept when the user chose not to drop duplicates.
    """
    base = (df["date"].dt.strftime("%Y-%m-%d") + "|" + df["description"].str.lower().str.strip()
            + "|" + df["amount"].map(lambda a: f"{a:.2f}") + "|" + df["type"])
    occ = base.groupby(base).cumcount().astype(str)
    return [hashlib.sha256(f"{b}#{o}".encode()).hexdigest() for b, o in zip(base, occ)]


class Repository:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = self._mem_conn or sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if self._mem_conn is None:
                conn.close()

    # ------------------------------------------------------------ transactions
    def insert_transactions(self, df: pd.DataFrame, source: str) -> tuple[int, int]:
        """Insert categorized rows; returns (inserted, skipped_as_duplicates)."""
        if df.empty:
            return 0, 0
        fps = fingerprints(df)
        now = _now()
        rows = [
            (d.strftime("%Y-%m-%d"), desc, float(a), t, cat, src,
             None if pd.isna(conf) else float(conf), source, fp, now)
            for d, desc, a, t, cat, src, conf, fp in zip(
                df["date"], df["description"], df["amount"], df["type"], df["category"],
                df["category_source"], df["category_confidence"], fps)
        ]
        with self._conn() as c:
            before = c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
            c.executemany(
                """INSERT OR IGNORE INTO transactions
                   (date, description, amount, type, category, category_source,
                    category_confidence, source, fingerprint, imported_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""", rows)
            after = c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        inserted = after - before
        return inserted, len(rows) - inserted

    def load_transactions(self) -> pd.DataFrame:
        with self._conn() as c:
            df = pd.read_sql_query(
                """SELECT id, date, description, amount, type, category, category_source,
                          category_confidence, source FROM transactions ORDER BY date, id""", c)
        df["date"] = pd.to_datetime(df["date"])
        df["amount"] = df["amount"].astype(float)
        return df

    def count_transactions(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]

    def update_categories(self, updates: dict[int, str]) -> int:
        """Manually set categories by transaction id (source = 'manual')."""
        valid = {int(k): v for k, v in updates.items() if v in config.ALL_CATEGORIES}
        if not valid:
            return 0
        with self._conn() as c:
            c.executemany(
                "UPDATE transactions SET category=?, category_source='manual', category_confidence=1.0 WHERE id=?",
                [(v, k) for k, v in valid.items()])
        return len(valid)

    def set_ai_categories(self, updates: dict[int, tuple[str, float]]) -> int:
        """Store reviewed AI suggestions (source 'ai'). Manual labels are never overwritten."""
        rows = [(cat, float(conf), int(i)) for i, (cat, conf) in updates.items()
                if cat in config.EXPENSE_CATEGORIES]
        if not rows:
            return 0
        with self._conn() as c:
            before = c.total_changes
            c.executemany("UPDATE transactions SET category=?, category_source='ai', category_confidence=? "
                          "WHERE id=? AND category_source <> 'manual' AND type='expense'", rows)
            return c.total_changes - before

    def update_auto_categories(self, df: pd.DataFrame) -> int:
        """Persist re-categorization results (never overwrites manual or reviewed AI labels)."""
        rows = [(cat, src, None if pd.isna(conf) else float(conf), int(i))
                for i, cat, src, conf in zip(df["id"], df["category"], df["category_source"],
                                             df["category_confidence"])]
        with self._conn() as c:
            c.executemany(
                """UPDATE transactions SET category=?, category_source=?, category_confidence=?
                   WHERE id=? AND category_source NOT IN ('manual', 'ai')""", rows)
        return len(rows)

    def delete_transactions(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._conn() as c:
            c.executemany("DELETE FROM transactions WHERE id=?", [(int(i),) for i in ids])
        return len(ids)

    def delete_by_source(self, source: str) -> int:
        with self._conn() as c:
            cur = c.execute("DELETE FROM transactions WHERE source=?", (source,))
            return cur.rowcount

    def sources(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(
                """SELECT source, COUNT(*) AS transactions, MIN(date) AS first_date,
                          MAX(date) AS last_date, MAX(imported_at) AS imported_at
                   FROM transactions GROUP BY source ORDER BY imported_at DESC""", c)

    def clear_all(self) -> None:
        with self._conn() as c:
            c.executescript("DELETE FROM transactions; DELETE FROM category_rules; "
                            "DELETE FROM budgets; DELETE FROM settings; DELETE FROM merchant_lookups; "
                            "DELETE FROM goal_contributions; DELETE FROM goals;")

    # ------------------------------------------------------------ category rules
    def add_rules(self, rules: dict[str, str]) -> None:
        now = _now()
        with self._conn() as c:
            c.executemany(
                "INSERT INTO category_rules(pattern, category, created_at) VALUES (?,?,?) "
                "ON CONFLICT(pattern) DO UPDATE SET category=excluded.category",
                [(p, cat, now) for p, cat in rules.items() if p])

    def get_rules(self) -> dict[str, str]:
        with self._conn() as c:
            return dict(c.execute("SELECT pattern, category FROM category_rules").fetchall())

    def delete_rule(self, pattern: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM category_rules WHERE pattern=?", (pattern,))

    # ------------------------------------------------------------ budgets
    def set_budget(self, category: str, monthly_limit: float | None) -> None:
        if category != TOTAL_BUDGET_KEY and category not in config.EXPENSE_CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        with self._conn() as c:
            if monthly_limit is None or monthly_limit <= 0:
                c.execute("DELETE FROM budgets WHERE category=?", (category,))
            else:
                c.execute("INSERT INTO budgets(category, monthly_limit) VALUES (?,?) "
                          "ON CONFLICT(category) DO UPDATE SET monthly_limit=excluded.monthly_limit",
                          (category, float(monthly_limit)))

    def get_budgets(self) -> dict[str, float]:
        with self._conn() as c:
            return {k: float(v) for k, v in c.execute("SELECT category, monthly_limit FROM budgets")}

    # ------------------------------------------------------------ settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO settings(key, value) VALUES (?,?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    # ------------------------------------------------------------ web lookups (cache)
    def get_lookups(self, merchants: list[str] | None = None) -> dict[str, dict]:
        with self._conn() as c:
            rows = c.execute("SELECT merchant, business, category, confidence FROM merchant_lookups").fetchall()
        out = {r[0]: {"business": r[1], "category": r[2], "confidence": float(r[3])} for r in rows}
        if merchants is not None:
            out = {m: out[m] for m in merchants if m in out}
        return out

    def save_lookup(self, merchant: str, business: str, category: str, confidence: float) -> None:
        if category not in config.EXPENSE_CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO merchant_lookups VALUES (?, ?, ?, ?, ?)",
                      (merchant, business[:200], category, float(confidence), _now()))

    # ------------------------------------------------------------ goals
    def add_goal(self, name: str, target_amount: float, target_date, start_date,
                 initial_amount: float = 0.0, mode: str = "auto") -> int:
        name = (name or "").strip()[:80]
        if not name:
            raise ValueError("Give the goal a name.")
        if not target_amount or target_amount <= 0:
            raise ValueError("The target amount must be greater than zero.")
        if initial_amount < 0:
            raise ValueError("The amount already saved cannot be negative.")
        if mode not in ("auto", "manual"):
            raise ValueError("Unknown goal mode.")
        td, sd = pd.Timestamp(target_date).normalize(), pd.Timestamp(start_date).normalize()
        if td <= sd:
            raise ValueError("The target date must be after the start date.")
        with self._conn() as c:
            cur = c.execute("INSERT INTO goals (name, target_amount, target_date, start_date, initial_amount, "
                            "mode, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (name, float(target_amount), td.strftime("%Y-%m-%d"), sd.strftime("%Y-%m-%d"),
                             float(initial_amount), mode, _now()))
            return int(cur.lastrowid)

    def get_goals(self) -> pd.DataFrame:
        with self._conn() as c:
            df = pd.read_sql_query("SELECT * FROM goals ORDER BY target_date, id", c)
        for col in ("target_date", "start_date"):
            df[col] = pd.to_datetime(df[col])
        return df

    def delete_goal(self, goal_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM goal_contributions WHERE goal_id = ?", (int(goal_id),))
            c.execute("DELETE FROM goals WHERE id = ?", (int(goal_id),))

    def add_contribution(self, goal_id: int, date, amount: float, note: str = "") -> None:
        if not amount:
            raise ValueError("The amount cannot be zero.")
        with self._conn() as c:
            if c.execute("SELECT 1 FROM goals WHERE id = ?", (int(goal_id),)).fetchone() is None:
                raise ValueError("That goal no longer exists.")
            c.execute("INSERT INTO goal_contributions (goal_id, date, amount, note) VALUES (?, ?, ?, ?)",
                      (int(goal_id), pd.Timestamp(date).strftime("%Y-%m-%d"), float(amount), (note or "")[:120]))

    def get_contributions(self, goal_id: int | None = None) -> pd.DataFrame:
        q, args = "SELECT * FROM goal_contributions", ()
        if goal_id is not None:
            q, args = q + " WHERE goal_id = ?", (int(goal_id),)
        with self._conn() as c:
            df = pd.read_sql_query(q + " ORDER BY date, id", c, params=args)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def delete_contribution(self, contribution_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM goal_contributions WHERE id = ?", (int(contribution_id),))
