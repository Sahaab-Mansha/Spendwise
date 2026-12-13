import pandas as pd
import pytest

from spendwise import config, pipeline, reports, synthetic
from spendwise.db import TOTAL_BUDGET_KEY, Repository
from tests.conftest import make_tx


@pytest.fixture
def repo(tmp_path):
    return Repository(tmp_path / "test.db")


def sample():
    return make_tx([
        ("2026-01-02", "FOODPANDA ORDER", 1500, "expense", None),
        ("2026-01-02", "FOODPANDA ORDER", 1500, "expense", None),   # genuine repeat in the same file
        ("2026-01-03", "MY TAILOR 12", 3000, "expense", None),
        ("2026-01-01", "SALARY", 100000, "income", None),
    ])


def test_insert_and_reimport_is_idempotent(repo):
    r1 = pipeline.import_transactions(repo, sample(), "a.csv", use_ml=False)
    assert r1["inserted"] == 4
    r2 = pipeline.import_transactions(repo, sample(), "a.csv", use_ml=False)
    assert r2["inserted"] == 0 and r2["skipped_existing"] == 4
    df = repo.load_transactions()
    assert len(df) == 4 and df["date"].dtype.kind == "M"


def test_manual_correction_creates_rule_and_survives_recategorize(repo):
    pipeline.import_transactions(repo, sample(), "a.csv", use_ml=False)
    df = repo.load_transactions()
    tailor_id = int(df.loc[df["description"] == "MY TAILOR 12", "id"].iloc[0])
    assert df.loc[df["id"] == tailor_id, "category"].iloc[0] == "Other"
    pipeline.apply_manual_corrections(repo, df, {tailor_id: "Shopping"}, remember=True)
    pipeline.recategorize(repo)
    df = repo.load_transactions()
    row = df[df["id"] == tailor_id].iloc[0]
    assert row["category"] == "Shopping" and row["category_source"] == "manual"
    # the rule applies to a new import of the same merchant with a different reference number
    new = make_tx([("2026-02-01", "MY TAILOR 98", 2000, "expense", None)])
    pipeline.import_transactions(repo, new, "b.csv")
    df = repo.load_transactions()
    assert df.loc[df["description"] == "MY TAILOR 98", "category_source"].iloc[0] == "user rule"


def test_invalid_category_update_ignored(repo):
    pipeline.import_transactions(repo, sample(), "a.csv", use_ml=False)
    assert repo.update_categories({1: "NotACategory"}) == 0


def test_budgets_settings_delete_and_clear(repo):
    repo.set_budget(TOTAL_BUDGET_KEY, 100000)
    repo.set_budget("Food", 20000)
    assert repo.get_budgets() == {TOTAL_BUDGET_KEY: 100000.0, "Food": 20000.0}
    repo.set_budget("Food", 0)
    assert "Food" not in repo.get_budgets()
    with pytest.raises(ValueError):
        repo.set_budget("Bogus", 10)
    repo.set_setting("currency", "USD")
    assert repo.get_setting("currency") == "USD"
    pipeline.import_transactions(repo, sample(), "a.csv", use_ml=False)
    assert repo.delete_by_source("a.csv") == 4
    pipeline.import_transactions(repo, sample(), "a.csv", use_ml=False)
    repo.clear_all()
    assert repo.count_transactions() == 0 and repo.get_budgets() == {} and repo.get_setting("currency") is None


def test_sql_injection_safe(repo):
    evil = make_tx([("2026-01-01", "x'); DROP TABLE transactions; --", 10, "expense", None)])
    pipeline.import_transactions(repo, evil, "'; DROP TABLE budgets; --", use_ml=False)
    assert repo.count_transactions() == 1
    repo.set_budget("Food", 10)
    assert repo.get_budgets() == {"Food": 10.0}


def test_synthetic_dataset_shape(demo_df):
    assert demo_df.attrs["source"] == config.SYNTHETIC_SOURCE
    assert demo_df["date"].min() == pd.Timestamp("2025-12-01")
    assert demo_df["date"].max() <= pd.Timestamp("2026-11-30")
    assert demo_df["date"].dt.to_period("M").nunique() == 12
    assert set(demo_df["type"]) == {"income", "expense"}
    assert (demo_df["amount"] > 0).all()
    # deterministic
    again = synthetic.generate_synthetic(seed=7, end_date=pd.Timestamp("2026-11-30"))
    pd.testing.assert_frame_equal(demo_df, again)


def test_synthetic_csv_roundtrip(demo_df):
    from spendwise import importer

    raw = importer.read_file("s.csv", synthetic.to_csv_bytes(demo_df))
    m = importer.suggest_mapping(raw)
    res = importer.clean_transactions(raw, m, importer.suggest_amount_mode(m), drop_duplicates=False,
                                      today=pd.Timestamp("2026-12-12"))
    assert len(res.clean) == len(demo_df)
    assert res.clean["amount"].sum() == pytest.approx(demo_df["amount"].sum())


def test_pdf_report(demo_categorized):
    pdf = reports.build_report(demo_categorized, period_label="Test", budget_limits={"Food": 50000},
                               is_synthetic=True)
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000


def test_pdf_report_sections_and_small_data():
    df = make_tx([("2026-01-01", "KFC", 100, "expense", "Food"), ("2026-01-02", "SALARY", 1000, "income", "Income")])
    pdf = reports.build_report(df, period_label="Tiny", sections={"summary", "forecast", "anomalies"})
    assert pdf.startswith(b"%PDF")      # degrades gracefully with too little data


def test_pdf_report_empty_raises():
    with pytest.raises(ValueError):
        reports.build_report(make_tx([]), period_label="x")
