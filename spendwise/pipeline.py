"""Workflows that combine categorization, ML training and persistence."""

from __future__ import annotations

import pandas as pd

from . import config
from .categorizer import MLCategorizer, categorize, normalize_description, train_ml
from .db import Repository

TRUSTED_SOURCES = {"manual", "keyword", "user rule", "import", "ai"}


def training_data(existing: pd.DataFrame) -> pd.DataFrame:
    """Expense rows whose label is trustworthy enough to learn from."""
    if existing.empty:
        return existing
    m = (existing["type"] == "expense") & existing["category_source"].isin(TRUSTED_SOURCES)
    return existing.loc[m, ["description", "category"]]


def build_model(repo: Repository, extra: pd.DataFrame | None = None) -> MLCategorizer:
    """Train TF-IDF + LogReg on the user's labelled data (plus optional extra
    labelled rows) and the seed corpus."""
    data = training_data(repo.load_transactions())
    if extra is not None and not extra.empty:
        data = pd.concat([data, training_data(extra)], ignore_index=True)
    if data.empty:
        return train_ml(pd.Series(dtype=str), pd.Series(dtype=str), include_seed=True)
    return train_ml(data["description"], data["category"], include_seed=True)


def categorize_two_pass(repo: Repository, df: pd.DataFrame, use_ml: bool = True) -> pd.DataFrame:
    """Pass 1: rules/keywords. Pass 2: train the ML model on everything that is
    now confidently labelled (stored data + this batch) and use it only for
    the rows pass 1 could not classify."""
    rules = repo.get_rules()
    first = categorize(df, user_rules=rules, model=None)
    pending = first["category_source"] == "default"
    if not use_ml or not pending.any():
        return first
    model = build_model(repo, extra=first)
    second = categorize(df.loc[pending], user_rules=rules, model=model)
    first.loc[pending, ["category", "category_source", "category_confidence"]] = \
        second[["category", "category_source", "category_confidence"]].values
    return first


def import_transactions(repo: Repository, clean: pd.DataFrame, source: str,
                        use_ml: bool = True) -> dict:
    """Categorize validated rows and store them. Returns a summary dict."""
    cat = categorize_two_pass(repo, clean, use_ml=use_ml)
    inserted, skipped = repo.insert_transactions(cat, source=source)
    counts = cat["category_source"].value_counts().to_dict()
    return {"inserted": inserted, "skipped_existing": skipped, "by_source": counts}


def recategorize(repo: Repository, use_ml: bool = True) -> int:
    """Re-run automatic categorization (manual and reviewed AI labels are kept)."""
    df = repo.load_transactions()
    if df.empty:
        return 0
    auto = df[~df["category_source"].isin(["manual", "ai"])].copy()
    # forget previous automatic labels (labels that came with the file are kept)
    auto.loc[auto["category_source"] != "import", "category"] = None
    res = categorize_two_pass(repo, auto, use_ml=use_ml)
    return repo.update_auto_categories(res)


def apply_manual_corrections(repo: Repository, df: pd.DataFrame, updates: dict[int, str],
                             remember: bool = True) -> int:
    """Save manual category changes; optionally remember them as rules so the
    same merchant is categorized the same way in future imports."""
    n = repo.update_categories(updates)
    if remember and n:
        desc = df.set_index("id")["description"]
        rules = {normalize_description(desc[i]): c for i, c in updates.items()
                 if i in desc.index and c in config.EXPENSE_CATEGORIES}
        repo.add_rules(rules)
    return n
