"""Unusual-transaction and abnormal-pattern detection (Isolation Forest).

Results flag transactions as *unusual* – statistically different from the
user's own history. They are prompts for review, never confirmed fraud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import config
from .categorizer import normalize_description

DISCLAIMER = ("Flags mark transactions that are statistically unusual compared with your own "
              "history. They are not confirmed fraud – review them and contact your bank only "
              "if you do not recognise a transaction.")


MIN_CATEGORY_SIZE = 5


def _robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        sd = x.std(ddof=0)
        mad = sd if sd and not np.isnan(sd) else 1.0
    return (x - med) / mad


def build_features(exp: pd.DataFrame) -> pd.DataFrame:
    """Per-transaction features used by the Isolation Forest."""
    f = pd.DataFrame(index=exp.index)
    log_amt = np.log1p(exp["amount"])
    f["log_amount"] = log_amt
    cat_z = log_amt.groupby(exp["category"]).transform(_robust_z)
    # Categories with very few transactions have no meaningful "typical" amount:
    # compare those rows with all expenses instead.
    small = exp.groupby("category")["category"].transform("size") < MIN_CATEGORY_SIZE
    f["category_z"] = cat_z.where(~small, _robust_z(log_amt)).fillna(0.0)
    merchant = exp["description"].map(normalize_description)
    f["merchant_rarity"] = -np.log1p(merchant.map(merchant.value_counts()))
    return f


def _explain(row: pd.Series, ctx: dict) -> str:
    cur = ctx["currency"]
    reasons = []
    ratio = row["amount"] / ctx["cat_median"].get(row["category"], np.nan)
    if np.isfinite(ratio) and ratio >= 2.5:
        reasons.append(f"{ratio:.1f}× the typical {row['category']} transaction "
                       f"(median {cur} {ctx['cat_median'][row['category']]:,.0f})")
    if row["amount"] >= ctx["p95"]:
        reasons.append("in the largest 5% of all your expenses")
    if row["amount"] >= ctx["cat_max"].get(row["category"], np.inf):
        reasons.append(f"largest {row['category']} expense in the period")
    if row["merchant_count"] == 1:
        reasons.append("only transaction with this merchant/description")
    if row.get("possible_duplicate", False):
        reasons.append("same description and amount charged again within 2 days (possible duplicate)")
    if not reasons:
        reasons.append("unusual combination of amount, category and merchant frequency")
    text = "; ".join(reasons)
    return text[:1].upper() + text[1:]


def detect_transaction_anomalies(df: pd.DataFrame, contamination: float = 0.02,
                                 currency: str = config.DEFAULT_CURRENCY,
                                 random_state: int = 42) -> pd.DataFrame:
    """Score every expense transaction.

    Returns the expense rows with ``anomaly_score`` (0-100, higher = more
    unusual), ``is_anomaly`` and ``explanation``. Raises ``ValueError`` when
    there is too little data for a meaningful model.
    """
    if not 0.001 <= contamination <= 0.2:
        raise ValueError("Sensitivity (contamination) must be between 0.1% and 20%.")
    exp = df[df["type"] == "expense"].copy()
    if len(exp) < config.MIN_TX_FOR_ANOMALY:
        raise ValueError(f"At least {config.MIN_TX_FOR_ANOMALY} expense transactions are needed "
                         f"for anomaly detection (found {len(exp)}).")
    feats = build_features(exp)
    X = StandardScaler().fit_transform(feats.values)
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state)
    model.fit(X)
    raw = -model.score_samples(X)              # higher = more anomalous
    lo, hi = raw.min(), raw.max()
    exp["anomaly_score"] = np.round(100 * (raw - lo) / (hi - lo), 1) if hi > lo else 0.0
    # Isolation Forest isolates outliers on both sides; only surface those
    # that are unusually *large* for their category (small purchases are not
    # a concern for the user).
    exp["is_anomaly"] = (model.predict(X) == -1) & (feats["category_z"] >= 1.0)

    # context for explanations
    merchant = exp["description"].map(normalize_description)
    exp["merchant_count"] = merchant.map(merchant.value_counts())
    key = merchant + "|" + exp["amount"].round(2).astype(str)
    exp = exp.sort_values("date")
    gap = exp.groupby(key.loc[exp.index])["date"].diff().dt.days
    exp["possible_duplicate"] = gap.le(2).fillna(False).astype(bool)
    ctx = {
        "currency": currency,
        "cat_median": exp.groupby("category")["amount"].median().to_dict(),
        "cat_max": exp.groupby("category")["amount"].max().to_dict(),
        "p95": float(exp["amount"].quantile(0.95)),
    }
    exp["explanation"] = [_explain(r, ctx) if a else "" for (_, r), a in
                          zip(exp.iterrows(), exp["is_anomaly"])]
    return exp.sort_values("anomaly_score", ascending=False)


def detect_unusual_days(df: pd.DataFrame, contamination: float = 0.03,
                        random_state: int = 42) -> pd.DataFrame:
    """Flag days whose spending pattern (total, count, largest item) is unusual."""
    exp = df[df["type"] == "expense"]
    if exp.empty:
        return pd.DataFrame()
    days = exp.groupby(exp["date"].dt.normalize()).agg(
        total=("amount", "sum"), transactions=("amount", "size"), largest=("amount", "max"))
    if len(days) < config.MIN_TX_FOR_ANOMALY:
        raise ValueError(f"At least {config.MIN_TX_FOR_ANOMALY} days with spending are needed.")
    X = StandardScaler().fit_transform(np.log1p(days.values))
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state)
    model.fit(X)
    raw = -model.score_samples(X)
    days["anomaly_score"] = np.round(100 * (raw - raw.min()) / (raw.max() - raw.min() or 1), 1)
    days["is_anomaly"] = model.predict(X) == -1
    med = days["total"].median()
    days["vs_median"] = days["total"] / med if med > 0 else np.nan
    # Only unusually *high* spending days are of interest to the user
    days["is_anomaly"] = days["is_anomaly"] & (days["total"] > med)
    days.index.name = "date"
    return days.reset_index().sort_values("anomaly_score", ascending=False)


def category_spikes(df: pd.DataFrame, z_threshold: float = 2.0, min_months: int = 4) -> pd.DataFrame:
    """Category-months whose spend is far above that category's own norm.

    Uses a leave-one-out z-score so a spike does not inflate its own baseline.
    """
    from .analytics import category_by_month

    piv = category_by_month(df)
    if piv.empty or piv.shape[1] < min_months:
        return pd.DataFrame(columns=["category", "month", "amount", "baseline", "z"])
    rows = []
    for cat, s in piv.iterrows():
        for m in s.index:
            others = s.drop(m)
            mu, sd = others.mean(), others.std(ddof=1)
            if sd > 0 and mu > 0:
                z = (s[m] - mu) / sd
                if z >= z_threshold:
                    rows.append({"category": cat, "month": str(m), "amount": float(s[m]),
                                 "baseline": float(mu), "z": float(z)})
    return pd.DataFrame(rows, columns=["category", "month", "amount", "baseline", "z"]) \
        .sort_values("z", ascending=False).reset_index(drop=True)
