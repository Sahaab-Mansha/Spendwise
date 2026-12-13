import pandas as pd
import pytest

from spendwise import categorizer as cz
from spendwise import config


@pytest.mark.parametrize("desc, expected", [
    ("POS 4471 FOODPANDA KARACHI", "Food"),
    ("IMTIAZ SUPER MARKET 1234", "Groceries"),
    ("CAREEM RIDE 9921", "Transport"),
    ("PSO FUEL STATION", "Transport"),
    ("METRO BUS CARD TOPUP", "Transport"),     # longer keyword beats "metro" (Groceries)
    ("DARAZ.PK ORDER 77", "Shopping"),
    ("CINEPAX OCEAN MALL", "Entertainment"),
    ("K-ELECTRIC BILL PAYMENT", "Utilities"),
    ("D. WATSON PHARMACY", "Healthcare"),
    ("COURSERA PLUS", "Education"),
    ("NETFLIX.COM", "Subscriptions"),
    ("ATM CASH WITHDRAWAL", "Cash"),
    ("IBFT TO AMMI FAMILY SUPPORT", "Transfers"),
    ("EDHI FOUNDATION DONATION", "Charity"),
    ("HOUSE RENT DECEMBER", "Housing"),
    ("BANK CHARGES SMS ALERT", "Taxes & Fees"),
    ("IFTAR DEAL KFC", "Food"),
    ("TAXI SERVICE", "Transport"),
])
def test_keyword_category(desc, expected):
    assert cz.keyword_category(desc) == expected


def test_keyword_no_match_and_no_substring_false_positive():
    assert cz.keyword_category("XJ-PAY 8812") is None
    assert cz.keyword_category("SMARTPHONE REPAIR") is None   # "mart" must not match inside "smart"


def test_normalize_description():
    assert cz.normalize_description("CAREEM RIDE #4471!!") == "careem ride"


def test_categorize_priorities():
    df = pd.DataFrame({
        "description": ["SALARY CREDIT", "FOODPANDA", "MY TAILOR SHOP 12", "XYZ", "KFC"],
        "amount": [1.0] * 5,
        "type": ["income", "expense", "expense", "expense", "expense"],
        "category": [None, None, None, None, "Shopping"],   # last row: category from file
        "date": pd.Timestamp("2026-01-01"),
    })
    rules = {cz.normalize_description("MY TAILOR SHOP 99"): "Shopping"}
    out = cz.categorize(df, user_rules=rules, model=None)
    assert out["category"].tolist() == ["Income", "Food", "Shopping", "Other", "Shopping"]
    assert out["category_source"].tolist() == ["rule", "keyword", "user rule", "default", "import"]


@pytest.fixture(scope="module")
def trained(demo_df):
    lab = cz.categorize(demo_df)
    kw = lab[lab["category_source"] == "keyword"]
    return cz.train_ml(kw["description"], kw["category"])


@pytest.mark.parametrize("desc, expected", [
    ("FOODPNDA PK 2385", "Food"),
    ("IMTZ SUPERMKT 3734", "Groceries"),
    ("CRM RIDE HAILING 4753", "Transport"),
])
def test_ml_generalizes_to_misspelled_merchants(trained, desc, expected):
    assert cz.keyword_category(desc) is None          # keywords cannot classify these
    labels, probs = trained.predict([desc])
    assert labels[0] == expected
    assert probs[0] >= cz.ML_CONFIDENCE_THRESHOLD


def test_ml_low_confidence_falls_back_to_other(trained):
    df = pd.DataFrame({"description": ["QWZX 0000 VVV"], "amount": [10.0], "type": ["expense"],
                       "date": pd.Timestamp("2026-01-01")})
    out = cz.categorize(df, model=trained, threshold=0.99)
    assert out.loc[0, "category"] == "Other" and out.loc[0, "category_source"] == "default"


def test_ml_classes_are_expense_categories(trained):
    assert set(trained.classes) <= set(config.EXPENSE_CATEGORIES)


def test_evaluate_ml_returns_metrics(demo_categorized):
    exp = demo_categorized[demo_categorized["type"] == "expense"]
    res = cz.evaluate_ml(exp["description"], exp["category"])
    assert 0 <= res["ml_accuracy"] <= 1 and 0 <= res["ml_macro_f1"] <= 1
    assert res["n_test"] > 0 and res["n_train"] > res["n_test"]
    assert res["ml_accuracy"] > 0.7


def test_evaluate_ml_requires_data():
    with pytest.raises(ValueError):
        cz.evaluate_ml(pd.Series(["kfc", "careem"]), pd.Series(["Food", "Transport"]))
