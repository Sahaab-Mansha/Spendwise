import json
import os

import pandas as pd
import pytest

from spendwise import ai_categorizer as aic
from spendwise import llm, pipeline
from spendwise.ai_agent import AIError, Reply
from spendwise.db import Repository
from tests.conftest import make_tx
from tests.test_ai import FakeClient


@pytest.fixture
def repo(tmp_path):
    r = Repository(tmp_path / "c.db")
    df = make_tx([
        ("2026-01-02", "CHAAYE KHANA F7 1234", 900, "expense", None),
        ("2026-01-09", "CHAAYE KHANA F7 9876", 1100, "expense", None),
        ("2026-01-03", "XJ-PAY 8812", 37000, "expense", None),
        ("2026-01-04", "MISC PAYMENT", 5000, "expense", "Other"),           # category from the file → Other
        ("2026-01-05", "FOODPANDA", 1500, "expense", None),               # keyword → Food
        ("2026-01-01", "SALARY", 100000, "income", None),
    ])
    pipeline.import_transactions(r, df, "t.csv", use_ml=False)
    return r


def test_candidates_and_grouping(repo):
    df = repo.load_transactions()
    unc = aic.candidates(df, "uncategorized")
    assert set(unc["description"]) == {"CHAAYE KHANA F7 1234", "CHAAYE KHANA F7 9876", "XJ-PAY 8812"}
    assert "MISC PAYMENT" not in set(unc["description"])
    assert "MISC PAYMENT" in set(aic.candidates(df, "all_other")["description"])
    g = aic.group_descriptions(unc)
    assert len(g) == 2                                   # both Chaaye Khana rows share one merchant
    top = g.iloc[0]
    assert top["transactions"] == 2 and len(top["ids"]) == 2


def test_suggest_maps_by_id_and_validates(repo):
    g = aic.group_descriptions(aic.candidates(repo.load_transactions()))
    reply = {"results": [
        {"id": 0, "category": "food", "confidence": 0.92, "reason": "Cafe chain"},
        {"id": 1, "category": "Gambling", "confidence": 0.99},       # invalid category → ignored
        {"id": 7, "category": "Food", "confidence": 1},              # unknown id → ignored
    ]}
    client = FakeClient([Reply(json.dumps(reply))])
    out = aic.suggest(client, g)
    assert out.loc[0, "suggested"] == "Food" and out.loc[0, "accept"]
    assert out.loc[1, "suggested"] == "Other" and not out.loc[1, "accept"] and out.loc[1, "confidence"] == 0
    sent = client.requests[0]["messages"][1]["content"]
    assert "CHAAYE KHANA" in sent and "37000" not in sent and "2026" not in sent   # descriptions only
    assert client.requests[0]["json_mode"] is True


def test_apply_saves_ai_labels_rules_and_survives_recategorize(repo):
    g = aic.group_descriptions(aic.candidates(repo.load_transactions()))
    client = FakeClient([Reply(json.dumps({"results": [{"id": 0, "category": "Food", "confidence": 0.9},
                                                       {"id": 1, "category": "Shopping", "confidence": 0.3}]}))])
    sugg = aic.suggest(client, g)
    assert aic.apply(repo, sugg, remember=True) == 2          # only the accepted group (2 transactions)
    df = repo.load_transactions()
    chaaye = df[df["description"].str.startswith("CHAAYE")]
    assert (chaaye["category"] == "Food").all() and (chaaye["category_source"] == "ai").all()
    assert df.loc[df["description"] == "XJ-PAY 8812", "category"].iloc[0] == "Other"
    pipeline.recategorize(repo)
    df = repo.load_transactions()
    assert (df.loc[df["description"].str.startswith("CHAAYE"), "category_source"] == "ai").all()
    # remembered as a rule for the next import
    pipeline.import_transactions(repo, make_tx([("2026-02-01", "CHAAYE KHANA F7 5555", 800, "expense", None)]),
                                 "u.csv", use_ml=False)
    df = repo.load_transactions()
    row = df[df["description"] == "CHAAYE KHANA F7 5555"].iloc[0]
    assert row["category"] == "Food" and row["category_source"] == "user rule"


def test_manual_labels_never_overwritten(repo):
    df = repo.load_transactions()
    xid = int(df.loc[df["description"] == "XJ-PAY 8812", "id"].iloc[0])
    repo.update_categories({xid: "Shopping"})
    assert repo.set_ai_categories({xid: ("Food", 0.9)}) == 0
    assert repo.load_transactions().set_index("id").loc[xid, "category"] == "Shopping"


def test_bad_responses():
    g = pd.DataFrame({"merchant": ["a"], "description": ["A"], "transactions": [1], "ids": [[1]]})
    with pytest.raises(AIError):
        aic.suggest(FakeClient([Reply("not json")]), g)
    with pytest.raises(AIError):
        aic.suggest(FakeClient([RuntimeError("down")]), g)
    with pytest.raises(AIError):
        aic.suggest(FakeClient([]), g.iloc[0:0])


def test_batches_large_inputs():
    n = aic.BATCH_SIZE + 5
    g = pd.DataFrame({"merchant": [f"m{i}" for i in range(n)], "description": [f"SHOP {i}" for i in range(n)],
                      "transactions": 1, "ids": [[i] for i in range(n)]})
    r1 = {"results": [{"id": j, "category": "Shopping", "confidence": 0.8} for j in range(aic.BATCH_SIZE)]}
    r2 = {"results": [{"id": j, "category": "Food", "confidence": 0.8} for j in range(5)]}
    client = FakeClient([Reply(json.dumps(r1)), Reply(json.dumps(r2))])
    out = aic.suggest(client, g)
    assert len(client.requests) == 2
    assert out["suggested"].iloc[0] == "Shopping" and out["suggested"].iloc[-1] == "Food"


def test_env_file_loading(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nGROQ_API_KEY=from-file\nGROQ_MODEL='m-1'\n")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert llm.load_env_file(f)
    assert os.environ["GROQ_API_KEY"] == "from-file" and llm.model_name() == "m-1"
    assert llm.is_configured()
    # a real environment variable wins over the file
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    llm.load_env_file(f)
    assert os.environ["GROQ_API_KEY"] == "from-env"


def test_empty_key_is_not_configured(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    assert not llm.is_configured()
