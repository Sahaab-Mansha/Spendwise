import pandas as pd
import pytest

from spendwise import anomaly


def test_injected_anomalies_are_detected(demo_df, demo_categorized):
    scored = anomaly.detect_transaction_anomalies(demo_categorized)
    flagged = " | ".join(scored.loc[scored["is_anomaly"], "description"])
    injected = [d for d in demo_df.attrs["injected_anomalies"] if d != "NETFLIX.COM"]  # duplicate checked below
    hits = [d for d in injected if d.split(" {")[0][:20] in flagged]
    assert len(hits) >= 5, f"only {hits} detected"
    # flagged set stays small (no flood of false positives)
    assert scored["is_anomaly"].sum() <= 0.03 * len(scored)


def test_scores_and_explanations(demo_categorized):
    scored = anomaly.detect_transaction_anomalies(demo_categorized)
    assert scored["anomaly_score"].between(0, 100).all()
    assert scored["anomaly_score"].max() == 100
    flagged = scored[scored["is_anomaly"]]
    assert (flagged["explanation"].str.len() > 10).all()
    assert (scored.loc[~scored["is_anomaly"], "explanation"] == "").all()
    # sorted by score descending
    assert scored["anomaly_score"].is_monotonic_decreasing
    # language never asserts fraud
    assert not flagged["explanation"].str.contains("fraud", case=False).any()


def test_duplicate_charge_detected(demo_categorized):
    scored = anomaly.detect_transaction_anomalies(demo_categorized)
    dup = scored[scored["possible_duplicate"]]
    assert "NETFLIX.COM" in dup["description"].tolist()


def test_deterministic(demo_categorized):
    a = anomaly.detect_transaction_anomalies(demo_categorized)
    b = anomaly.detect_transaction_anomalies(demo_categorized)
    pd.testing.assert_series_equal(a["anomaly_score"], b["anomaly_score"])


def test_sensitivity_increases_flags(demo_categorized):
    low = anomaly.detect_transaction_anomalies(demo_categorized, contamination=0.01)["is_anomaly"].sum()
    high = anomaly.detect_transaction_anomalies(demo_categorized, contamination=0.10)["is_anomaly"].sum()
    assert high >= low


def test_insufficient_data_raises(demo_categorized):
    with pytest.raises(ValueError):
        anomaly.detect_transaction_anomalies(demo_categorized.head(20))
    with pytest.raises(ValueError):
        anomaly.detect_transaction_anomalies(demo_categorized, contamination=0.5)


def test_unusual_days_only_high_side(demo_categorized):
    days = anomaly.detect_unusual_days(demo_categorized)
    flagged = days[days["is_anomaly"]]
    assert len(flagged) > 0
    assert (flagged["total"] > days["total"].median()).all()


def test_category_spikes(demo_categorized):
    spikes = anomaly.category_spikes(demo_categorized)
    top = spikes.iloc[0]
    assert top["category"] == "Healthcare" and top["month"] == "2026-04"   # injected hospital bill
    assert (spikes["z"] >= 2).all()
