"""Smoke tests: every page renders without exceptions (empty and with demo data)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["views/dashboard.py", "views/insights.py", "views/import_transactions.py", "views/transactions.py",
         "views/analytics.py", "views/anomalies.py", "views/forecasting.py", "views/budgets.py",
         "views/reports.py", "views/goals.py", "views/chat.py", "views/ai_analyst.py"]


@pytest.fixture
def persistent_db(tmp_path, monkeypatch):
    db = tmp_path / "app.db"
    monkeypatch.setenv("SPENDWISE_STORAGE", "persistent")
    monkeypatch.setenv("SPENDWISE_DB_PATH", str(db))
    return db


def run(page=None):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_pages_empty_db(persistent_db, page):
    at = run(page)
    assert not at.exception


def test_demo_load_then_all_pages(persistent_db):
    at = run("views/import_transactions.py")
    next(b for b in at.button if b.label == "Load synthetic demo data").click().run()
    assert not at.exception
    from spendwise.db import Repository

    assert Repository(persistent_db).count_transactions() > 500
    for page in PAGES:
        at = run(page)
        assert not at.exception, (page, [e.message for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
    at = run("views/dashboard.py")
    html = " ".join(m.value for m in at.markdown)
    assert "Synthetic demo data" in html and "PKR" in html


def test_session_storage_is_isolated(monkeypatch):
    monkeypatch.delenv("SPENDWISE_STORAGE", raising=False)
    a, b = run(), run()
    assert a.session_state["repo"].path != b.session_state["repo"].path
