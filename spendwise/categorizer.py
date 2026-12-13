"""Expense categorization.

Three layers, applied in priority order by :func:`categorize`:

1. **User rules** – categories the user set manually (learned per normalized
   description), so a correction applies to all matching future imports.
2. **Keyword rules** – a curated dictionary of Pakistani & global merchants.
3. **ML model** – TF-IDF (word + character n-grams) + Logistic Regression,
   trained on the user's labelled transactions (manual + keyword-matched) plus
   a small seed corpus. Used for transactions keywords cannot classify, and
   only when its predicted probability clears a confidence threshold.

Income transactions are always labelled ``Income``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from . import config

KEYWORDS: dict[str, list[str]] = {
    "Food": [
        "foodpanda", "food panda", "kfc", "mcdonald", "burger", "pizza", "domino", "hardee",
        "savour", "cheezious", "kababjees", "subway", "starbucks", "gloria jean", "tim hortons",
        "restaurant", "cafe", "café", "bakery", "dhaba", "biryani", "karahi", "tikka", "shawarma",
        "student biryani", "bundu khan", "monal", "butlers", "coffee", "chai", "tea house",
        "ginsoy", "hot n spicy", "optp", "johnny rockets", "nandos", "nando's", "dunkin",
    ],
    "Groceries": [
        "imtiaz", "carrefour", "metro cash", "metro ", "al-fatah", "al fatah", "naheed",
        "chase up", "chaseup", "hyperstar", "greenvalley", "green valley", "springs", "jalal sons",
        "grocery", "groceries", "mart", "supermarket", "kiryana", "general store", "utility store",
        "panda mart", "pandamart", "bazaar", "sabzi", "fruit", "milk shop", "dairy", "aghas",
    ],
    "Transport": [
        "careem", "uber", "indrive", "indriver", "bykea", "yango", "pso", "shell", "total parco",
        "attock petroleum", "petrol", "fuel", "cng", "hascol", "motorway", "toll", "parking",
        "daewoo", "faisal movers", "metro bus", "orange line", "pia", "airblue", "serene air",
        "airsial", "fly jinnah", "railway", "taxi", "rickshaw", "mtag", "e-tag", "car wash",
    ],
    "Shopping": [
        "daraz", "khaadi", "gul ahmed", "sapphire", "j.", "junaid jamshed", "outfitters",
        "bata", "servis", "alkaram", "nishat", "limelight", "breakout", "zara", "h&m",
        "ideas", "bonanza", "engine", "amazon", "aliexpress", "temu", "shein", "electronics",
        "mobile shop", "ishopping", "telemart", "clothing", "apparel", "shoes", "mall",
        "dolmen", "packages mall", "emporium", "lucky one", "hush puppies", "interwood", "habitt",
    ],
    "Entertainment": [
        "cinepax", "nueplex", "atrium", "cinestar", "cinema", "cineplex", "bookme",
        "steam", "playstation", "xbox", "nintendo", "pubg", "game", "concert", "bowling",
        "arcade", "joyland", "sindbad", "funland", "event", "theme park", "go karting",
    ],
    "Utilities": [
        "k-electric", "k electric", "kelectric", "lesco", "iesco", "fesco", "mepco", "gepco",
        "pesco", "hesco", "electricity", "sngpl", "ssgc", "sui gas", "gas bill", "ptcl",
        "nayatel", "stormfiber", "storm fiber", "wateen", "fiberlink", "internet", "jazz",
        "zong", "telenor", "ufone", "mobile load", "easyload", "water board", "kwsc", "wasa",
        "utility bill", "bill payment", "broadband",
    ],
    "Healthcare": [
        "shaukat khanum", "aga khan", "akuh", "chughtai", "excel lab", "dr. essa", "essa lab",
        "d. watson", "d watson", "dwatson", "servaid", "fazal din", "pharmacy", "medical",
        "hospital", "clinic", "doctor", "dental", "dentist", "lab test", "medicine", "health",
        "sehat", "marham", "oladoc", "optical", "eye care", "physio",
    ],
    "Education": [
        "tuition", "school", "college", "university", "lums", "nust", "fast nuces", "iba",
        "comsats", "beaconhouse", "city school", "coursera", "udemy", "edx", "skillshare",
        "liberty books", "readings", "saeed book", "book", "stationery", "academy", "exam fee",
        "course", "admission", "semester fee", "ielts", "toefl",
    ],
    "Subscriptions": [
        "netflix", "spotify", "youtube premium", "youtube", "amazon prime", "prime video",
        "disney", "icloud", "apple.com", "google one", "google storage", "chatgpt", "openai",
        "claude.ai", "anthropic", "microsoft 365", "office 365", "canva", "adobe", "tapmad",
        "myco", "starzplay", "shahid", "patreon", "linkedin premium", "dropbox", "notion",
        "github", "subscription", "membership", "gym",
    ],
    "Housing": [
        "house rent", "rent ", "landlord", "maintenance charges", "society maintenance", "society charges",
        "property", "estate agent", "plumber", "electrician", "carpenter", "home repair", "furniture repair",
        "dha maintenance", "bahria town maintenance",
    ],
    "Charity": [
        "zakat", "sadqa", "sadaqah", "donation", "edhi", "charity", "chhipa", "saylani", "akhuwat",
        "alkhidmat", "al-khidmat", "jdc", "indus hospital donation", "skmch donation", "fitrana", "qurbani",
    ],
    "Taxes & Fees": [
        "bank charges", "service charge", "sms charges", "annual fee", "card fee", "excise", "fbr", "tax ", "income tax", "property tax",
        "withholding", "fed ", "token tax", "insurance", "takaful", "state life", "jubilee life",
        "efu ", "adamjee", "late payment", "penalty", "challan", "passport fee", "nadra",
    ],
    "Transfers": [
        "ibft", "raast", "transfer to", "funds transfer", "fund transfer", "interbank",
        "committee", "loan", "credit card payment", "card payment", "cc payment", "easypaisa transfer",
        "jazzcash transfer", "sent to", "family support",
    ],
    "Cash": [
        "atm", "cash withdrawal", "cash wdl", "atm wdl", "cash advance", "cheque cash", "cash cheque",
    ],
    "Other": [],
}

INCOME_HINTS = ["salary", "payroll", "freelance", "upwork", "fiverr", "payoneer", "profit",
                "dividend", "refund", "cashback", "received from", "transfer from", "bonus"]

ML_CONFIDENCE_THRESHOLD = 0.35


def normalize_description(text: str) -> str:
    """Lower-case, strip digits/IDs and punctuation noise for matching."""
    s = str(text).lower()
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"[^a-z&.'\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _keyword_pattern(kw: str) -> re.Pattern:
    kw = kw.lower().strip()
    # word boundary at start; allow suffixes (e.g. "mcdonald's")
    return re.compile(r"(?<![a-z])" + re.escape(kw))


_COMPILED = [(cat, kw, _keyword_pattern(kw)) for cat, kws in KEYWORDS.items() for kw in kws]
# Longer keywords first so "metro bus" (Transport) wins over "metro " (Groceries)
_COMPILED.sort(key=lambda t: -len(t[1]))


def keyword_category(description: str) -> str | None:
    """Return the category whose keyword matches, or None if nothing matches."""
    s = " " + str(description).lower() + " "
    for cat, _kw, pat in _COMPILED:
        if pat.search(s):
            return cat
    return None


# --------------------------------------------------------------------------
# ML model
# --------------------------------------------------------------------------
def _make_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize_description, ngram_range=(1, 2),
                                 min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_description, analyzer="char_wb",
                                 ngram_range=(3, 5), min_df=1, sublinear_tf=True)),
    ])
    # Regularization strength 0.2 (== C=5). scikit-learn >= 1.10 uses `alpha`,
    # older releases use `C`.
    try:
        clf = LogisticRegression(max_iter=2000, alpha=0.2, class_weight="balanced")
    except TypeError:
        clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def seed_corpus() -> pd.DataFrame:
    """Keyword list turned into weak training examples (cold-start help)."""
    rows = [(f"pos purchase {kw}", cat) for cat, kws in KEYWORDS.items() for kw in kws]
    return pd.DataFrame(rows, columns=["description", "category"])


@dataclass
class MLCategorizer:
    pipeline: Pipeline
    classes: list[str]
    n_train: int

    def predict(self, descriptions: list[str] | pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Return (labels, probabilities of the predicted label)."""
        proba = self.pipeline.predict_proba(list(descriptions))
        idx = proba.argmax(axis=1)
        return np.array(self.classes)[idx], proba[np.arange(len(idx)), idx]


def train_ml(descriptions: pd.Series, labels: pd.Series, include_seed: bool = True) -> MLCategorizer:
    """Train TF-IDF + Logistic Regression on labelled expense descriptions."""
    data = pd.DataFrame({"description": descriptions.astype(str), "category": labels})
    data = data[data["category"].isin(config.EXPENSE_CATEGORIES)]
    if include_seed:
        data = pd.concat([data, seed_corpus()], ignore_index=True)
    if data["category"].nunique() < 2:
        raise ValueError("At least two categories are needed to train the model.")
    pipe = _make_pipeline()
    pipe.fit(data["description"], data["category"])
    return MLCategorizer(pipeline=pipe, classes=list(pipe.classes_), n_train=len(data))


def evaluate_ml(descriptions: pd.Series, labels: pd.Series, test_size: float = 0.25,
                random_state: int = 42) -> dict:
    """Hold-out evaluation of the ML model vs. the keyword baseline.

    Duplicated descriptions are grouped so the same text never appears in both
    train and test (prevents an optimistic score from memorisation).
    """
    data = pd.DataFrame({"description": descriptions.astype(str), "category": labels})
    data = data[data["category"].isin(config.EXPENSE_CATEGORIES)]
    data["norm"] = data["description"].map(normalize_description)
    uniq = data.drop_duplicates("norm")
    if len(uniq) < config.MIN_SAMPLES_FOR_ML_CATEGORIZER or uniq["category"].nunique() < 2:
        raise ValueError(f"Need at least {config.MIN_SAMPLES_FOR_ML_CATEGORIZER} distinct labelled "
                         "descriptions across 2+ categories to evaluate the model.")
    counts = uniq["category"].value_counts()
    strat = uniq["category"] if counts.min() >= 2 else None
    tr, te = train_test_split(uniq, test_size=test_size, random_state=random_state, stratify=strat)
    model = train_ml(tr["description"], tr["category"], include_seed=True)
    pred, _ = model.predict(te["description"])
    kw = te["description"].map(lambda d: keyword_category(d) or "Other")
    return {
        "n_train": len(tr),
        "n_test": len(te),
        "ml_accuracy": float(accuracy_score(te["category"], pred)),
        "ml_macro_f1": float(f1_score(te["category"], pred, average="macro", zero_division=0)),
        "keyword_accuracy": float(accuracy_score(te["category"], kw)),
        "keyword_macro_f1": float(f1_score(te["category"], kw, average="macro", zero_division=0)),
    }


# --------------------------------------------------------------------------
# Combined categorization
# --------------------------------------------------------------------------
def categorize(
    df: pd.DataFrame,
    user_rules: dict[str, str] | None = None,
    model: MLCategorizer | None = None,
    threshold: float = ML_CONFIDENCE_THRESHOLD,
) -> pd.DataFrame:
    """Assign ``category``, ``category_source`` and ``category_confidence``.

    Rows that already carry a valid category (e.g. from the import file) keep
    it with source ``import``.
    """
    out = df.copy()
    user_rules = user_rules or {}
    n = len(out)
    cats = np.empty(n, dtype=object)
    srcs = np.empty(n, dtype=object)
    conf = np.full(n, np.nan)
    existing = out["category"] if "category" in out.columns else pd.Series([None] * n, index=out.index)
    pending: list[int] = []

    for i, (desc, typ, cur) in enumerate(zip(out["description"], out["type"], existing)):
        if typ == "income":
            cats[i], srcs[i], conf[i] = config.INCOME_CATEGORY, "rule", 1.0
            continue
        if isinstance(cur, str) and cur in config.EXPENSE_CATEGORIES:
            cats[i], srcs[i], conf[i] = cur, "import", 1.0
            continue
        norm = normalize_description(desc)
        if norm in user_rules:
            cats[i], srcs[i], conf[i] = user_rules[norm], "user rule", 1.0
            continue
        kw = keyword_category(desc)
        if kw:
            cats[i], srcs[i], conf[i] = kw, "keyword", 1.0
            continue
        pending.append(i)

    if pending:
        if model is not None:
            labels, probs = model.predict(out["description"].iloc[pending])
            for j, i in enumerate(pending):
                if probs[j] >= threshold:
                    cats[i], srcs[i], conf[i] = labels[j], "ml", round(float(probs[j]), 3)
                else:
                    cats[i], srcs[i], conf[i] = "Other", "default", round(float(probs[j]), 3)
        else:
            for i in pending:
                cats[i], srcs[i] = "Other", "default"

    out["category"] = cats
    out["category_source"] = srcs
    out["category_confidence"] = conf
    return out
