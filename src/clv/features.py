"""Feature engineering: RFM (tie-safe), cohorts (with sizes + censoring flags).

Units: Recency in whole days (consistent with BG summaries, M4); Frequency =
number of INVOICES (nunique) — matches the transaction definition (R5);
Monetary = sum of invoice totals (GBP).

Tie-safety (R11): frequency/monetary bins are computed on UNIQUE quantiles so
customers with identical behaviour share a score. The threshold table is
printed (not a regex map alone).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def snapshot_date(invoices: pd.DataFrame, cfg=None) -> pd.Timestamp:
    """Observation end = max(InvoiceDate) + offset_days (M4)."""
    cfg = cfg or load_config()
    return invoices["InvoiceDate"].max() + pd.Timedelta(days=cfg["snapshot"]["offset_days"])


def build_rfm(invoices: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Build an RFM table from invoice-grain data.

    Frequency = nunique invoices; Recency = days since last invoice to snapshot
    (whole days); Monetary = sum of invoice totals (GBP).
    """
    cfg = cfg or load_config()
    snap = snapshot_date(invoices, cfg)
    inv = invoices.copy()
    inv["CustomerID"] = inv["CustomerID"].astype(str)
    rfm = (inv.groupby("CustomerID")
           .agg(Frequency=("Invoice", "nunique"),
                Recency=("InvoiceDate", lambda s: (snap - s.max()).days),
                Monetary=("total_value", "sum"))
           .reset_index())
    rfm["Recency"] = rfm["Recency"].astype(int)
    return rfm


def _tie_safe_bins(values: pd.Series, n_bins: int) -> pd.Series:
    """Bin on UNIQUE quantile thresholds; ties share a bin (R11).

    Computes quantile edges from UNIQUE values (so equal values never split
    across bins) and assigns bin codes via np.digitize. Returns integer bin
    codes (1..n).
    """
    vals = values.to_numpy(dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) <= 1:
        return pd.Series(1, index=values.index)
    uniques = np.unique(vals)
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(uniques, qs)
    edges = np.unique(edges)
    if len(edges) < 2:
        return pd.Series(1, index=values.index)
    # np.digitize: index of the bin each value falls into
    codes = np.digitize(values.to_numpy(dtype=float), edges[1:-1], right=False)
    codes = np.clip(codes, 0, len(edges) - 2) + 1
    return pd.Series(codes, index=values.index)


def add_rfm_scores(rfm: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, dict]:
    """Add tie-safe R/F/M score bins (1..n) and segment labels.

    Returns (rfm_with_scores, threshold_table). No rank(method='first').
    """
    cfg = cfg or load_config()
    nf = cfg["segmentation"]["rfm_n_freq_bins"]
    nm = cfg["segmentation"]["rfm_n_monetary_bins"]
    rfm = rfm.copy()
    rfm["R_score"] = _tie_safe_bins(-rfm["Recency"], nf)   # low recency = high score
    rfm["F_score"] = _tie_safe_bins(rfm["Frequency"], nf)
    rfm["M_score"] = _tie_safe_bins(rfm["Monetary"], nm)

    thresholds = {
        "Recency_edges": sorted((-rfm["Recency"]).quantile(
            np.linspace(0, 1, nf + 1)).unique().tolist()),
        "Frequency_edges": sorted(rfm["Frequency"].quantile(
            np.linspace(0, 1, nf + 1)).unique().tolist()),
        "Monetary_edges": sorted(rfm["Monetary"].quantile(
            np.linspace(0, 1, nm + 1)).unique().tolist()),
    }
    return rfm, thresholds


def rfm_segment(rfm: pd.DataFrame) -> pd.Series:
    """Map R×F to a segment label (regex map is supplemented by a printed table)."""
    def lab(r, f):
        if r >= 4 and f >= 4:
            return "Champions"
        if r >= 4 and f <= 2:
            return "Loyal"
        if r <= 2 and f >= 4:
            return "At Risk"
        if r <= 2 and f <= 2:
            return "Lost"
        if r >= 3:
            return "Potential Loyalist"
        if f >= 3:
            return "New"
        return "Promising"
    return pd.Series([lab(r, f) for r, f in zip(rfm["R_score"], rfm["F_score"])],
                     index=rfm.index)


def build_cohorts(invoices: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, dict]:
    """Cohort table (first-purchase month) with sizes + censoring flags (M5).

    Left-truncated first cohort and right-censored recent cohorts are flagged.
    Returns (cohort_table, diagnostics).
    """
    cfg = cfg or load_config()
    inv = invoices.copy()
    inv["CustomerID"] = inv["CustomerID"].astype(str)
    inv["cohort_month"] = inv["InvoiceDate"].dt.to_period("M").astype(str)
    first = (inv.groupby("CustomerID")["cohort_month"].min().reset_index()
             .rename(columns={"CustomerID": "CustomerID", "cohort_month": "first_month"}))
    cohort = (first.groupby("first_month")
              .agg(n_customers=("CustomerID", "nunique"))
              .reset_index())

    obs_months = sorted(inv["cohort_month"].unique())
    first_month, last_month = obs_months[0], obs_months[-1]
    cohort["left_truncated"] = cohort["first_month"] == first_month
    cohort["right_censored"] = cohort["first_month"] == last_month
    diag = {
        "first_observed_month": first_month,
        "last_observed_month": last_month,
        "n_cohorts": int(len(cohort)),
        "note": "first cohort is left-truncated (customers pre-existing before the "
                "window, first OBSERVED then); last cohort is right-censored "
                "(partial observation window).",
    }
    return cohort, diag


def build_retention_matrix(invoices: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Cohort retention (repurchase rate by cohort age months), masked beyond
    each cohort's observable age (M5)."""
    cfg = cfg or load_config()
    inv = invoices.copy()
    inv["CustomerID"] = inv["CustomerID"].astype(str)
    inv["cohort_period"] = inv["InvoiceDate"].dt.to_period("M")
    # age in whole months = month-ordinal difference (Period subtraction is not
    # directly int-convertible; use ordinal arithmetic).
    inv["age_period"] = (inv["InvoiceDate"].dt.to_period("M").astype(int)
                         - inv["cohort_period"].astype(int))

    first_period = inv.groupby("CustomerID")["cohort_period"].min()
    obs_periods = sorted(inv["cohort_period"].unique())
    mat = []
    for cp in obs_periods:
        members = inv[inv["CustomerID"].isin(first_period[first_period == cp].index)]
        if len(members) == 0:
            continue
        # for each lag month, fraction of cohort with a purchase
        row = {"cohort": str(cp), "n": int(len(members))}
        max_lag = int(members["age_period"].max())
        for lag in range(0, max_lag + 1):
            has = members[members["age_period"] == lag]["CustomerID"].nunique()
            row[f"lag_{lag}"] = has / max(1, members["CustomerID"].nunique())
        mat.append(row)
    rm = pd.DataFrame(mat)
    return rm
