"""Tests for feature engineering (RFM tie-safe, cohorts, retention). SYNTHETIC."""
from __future__ import annotations

import pandas as pd

from tests.fixtures.make_synthetic import make_synthetic_invoices


def _clean_invoices(df, config):
    from clv.cleaning import clean_pipeline
    df = df.rename(columns={"Customer ID": "CustomerID"})
    ident, anon, man = clean_pipeline(df, config)
    return ident


def test_build_rfm_columns(config):
    from clv.features import build_rfm
    ident = _clean_invoices(make_synthetic_invoices(seed=21), config)
    rfm = build_rfm(ident, config)
    assert {"CustomerID", "Frequency", "Recency", "Monetary"} <= set(rfm.columns)
    assert (rfm["Recency"] >= 0).all()
    assert (rfm["Frequency"] >= 1).all()
    assert (rfm["Monetary"] >= 0).all()


def test_tie_safe_bins_no_rank_first(config):
    """R11: equal values share a bin (no rank(method='first') ties split)."""

    from clv.features import _tie_safe_bins
    vals = pd.Series([1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    codes = _tie_safe_bins(vals, 5)
    # the three 1.0 values must share ONE code
    assert codes[vals == 1.0].nunique() == 1


def test_add_rfm_scores_bounded(config):
    from clv.features import add_rfm_scores, build_rfm
    ident = _clean_invoices(make_synthetic_invoices(seed=22), config)
    rfm = build_rfm(ident, config)
    scored, thresholds = add_rfm_scores(rfm, config)
    nf = config["segmentation"]["rfm_n_freq_bins"]
    assert set(scored["R_score"].unique()).issubset(set(range(1, nf + 1)))
    assert "Frequency_edges" in thresholds


def test_build_cohorts_flags(config):
    from clv.features import build_cohorts
    ident = _clean_invoices(make_synthetic_invoices(seed=23), config)
    cohort, diag = build_cohorts(ident, config)
    assert "n_customers" in cohort.columns
    assert "left_truncated" in cohort.columns and "right_censored" in cohort.columns
    assert diag["n_cohorts"] == len(cohort)


def test_retention_matrix(config):
    from clv.features import build_retention_matrix
    ident = _clean_invoices(make_synthetic_invoices(seed=24), config)
    rm = build_retention_matrix(ident, config)
    assert "cohort" in rm.columns and "n" in rm.columns
    assert (rm[[c for c in rm.columns if c.startswith("lag_")]].to_numpy() >= 0).all()
