"""Session state: storage, data loading, caching and the global period filter.

Storage modes (env var ``SPENDWISE_STORAGE``):

* ``session`` (default) – every browser session gets its own temporary SQLite
  file, so on a shared deployment (e.g. Streamlit Community Cloud) users can
  never see each other's data. Data is gone when the session ends.
* ``persistent`` – a single SQLite file (``SPENDWISE_DB_PATH``, default
  ``data/spendwise.db``) that survives restarts. Use for local, single-user runs.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from .. import config
from ..db import Repository

PERIODS = ["All time", "Last 12 months", "Last 6 months", "Last 3 months", "Latest month", "Custom range"]


def storage_mode() -> str:
    mode = os.environ.get("SPENDWISE_STORAGE", "").strip().lower()
    if not mode:
        try:
            mode = str(st.secrets.get("SPENDWISE_STORAGE", "session")).lower()
        except Exception:
            mode = "session"
    return "persistent" if mode == "persistent" else "session"


def get_repo() -> Repository:
    if "repo" not in st.session_state:
        if storage_mode() == "persistent":
            path = Path(os.environ.get("SPENDWISE_DB_PATH", "data/spendwise.db"))
        else:
            sid = st.session_state.setdefault("session_id", uuid.uuid4().hex)
            path = Path(tempfile.gettempdir()) / "spendwise_sessions" / f"{sid}.db"
        st.session_state["repo"] = Repository(path)
    return st.session_state["repo"]


def data_version() -> int:
    return st.session_state.setdefault("data_version", 0)


def bump_version() -> None:
    """Call after any write so cached data and models are recomputed."""
    st.session_state["data_version"] = data_version() + 1
    st.session_state.pop("_memo", None)


def memo(name: str, key: tuple, fn: Callable[[], Any]) -> Any:
    """Per-session memoization keyed by data version (no cross-user cache)."""
    store = st.session_state.setdefault("_memo", {})
    full_key = (name, data_version()) + key
    if full_key not in store:
        store[full_key] = fn()
    return store[full_key]


def all_transactions() -> pd.DataFrame:
    return memo("transactions", (), lambda: get_repo().load_transactions())


def currency() -> str:
    return memo("currency", (), lambda: get_repo().get_setting("currency", config.DEFAULT_CURRENCY))


def has_synthetic(df: pd.DataFrame) -> bool:
    return bool(not df.empty and (df["source"] == config.SYNTHETIC_SOURCE).any())


def period_selector(df: pd.DataFrame) -> tuple[pd.Timestamp | None, pd.Timestamp | None, str]:
    """Sidebar period filter. Relative periods end at the latest transaction."""
    st.sidebar.markdown("**Analysis period**")
    if df.empty:
        st.sidebar.caption("Import transactions to enable filtering.")
        return None, None, "All time"
    dmin, dmax = df["date"].min(), df["date"].max()
    choice = st.sidebar.selectbox("Period", PERIODS, key="period_choice", label_visibility="collapsed")
    if choice == "All time":
        start, end = dmin, dmax
    elif choice == "Latest month":
        start, end = dmax.to_period("M").to_timestamp(), dmax
    elif choice == "Custom range":
        sel = st.sidebar.date_input("Date range", value=(dmin.date(), dmax.date()),
                                    min_value=dmin.date(), max_value=dmax.date(), key="period_custom")
        if isinstance(sel, (list, tuple)) and len(sel) == 2:
            start, end = pd.Timestamp(sel[0]), pd.Timestamp(sel[1])
        else:
            st.sidebar.caption("Select an end date.")
            start, end = pd.Timestamp(sel[0] if isinstance(sel, (list, tuple)) else sel), dmax
    else:
        n = int(choice.split()[1])
        start = max((dmax.to_period("M") - (n - 1)).to_timestamp(), dmin)
        end = dmax
    st.sidebar.caption(f"{start:%d %b %Y} – {end:%d %b %Y}")
    return start, end, f"{start:%d %b %Y} – {end:%d %b %Y}"


def filtered(df: pd.DataFrame) -> pd.DataFrame:
    start, end = st.session_state.get("period_bounds", (None, None))
    if df.empty or start is None:
        return df
    return df[(df["date"] >= start) & (df["date"] <= end)]


def period_bounds() -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    return st.session_state.get("period_bounds", (None, None))


def period_label() -> str:
    return st.session_state.get("period_label", "All time")
