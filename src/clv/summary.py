"""Summaries: lifetimes-style summaries + manual invoice-grain equivalents
and the day-collapse quantification (R5).

lifetimes' summary_data_from_transaction_data groups by customer+CALENDAR DAY
(freq="D"), so it counts purchase DAYS, not invoices. This module quantifies
that collapse: customers whose invoice count exceeds their day count, the
frequency shortfall, and the monetary-value difference between day-grain and
invoice-grain. The chosen transaction definition (invoice) matches RFM
Frequency (nunique invoices) and holdout actuals exactly.
"""
from __future__ import annotations

import pandas as pd

from .config import load_config


def manual_summary_invoice_grain(invoices: pd.DataFrame, cfg=None,
                                asof=None) -> pd.DataFrame:
    """Manual summary at INVOICE grain: frequency=nunique invoices, recency in
    days, monetary=sum of invoice totals (GBP), T=age in days since first
    purchase (BG/NBD requirement).

    Per the BG/NBD data requirement, recency is forced to 0 for frequency=0
    customers (no purchases -> no recency).

    ``asof`` lets the summary be computed at a specific origin. For temporal
    validation the holdout summary must be measured at the origin, not the
    global snapshot (otherwise T includes the already-observed holdout).
    """
    cfg = cfg or load_config()
    if asof is None:
        asof = _snapshot(invoices, cfg)
    inv = invoices.copy()
    inv["CustomerID"] = inv["CustomerID"].astype(str)
    s = (inv.groupby("CustomerID")
         .agg(frequency=("Invoice", "nunique"),
              recency=("InvoiceDate", lambda s: (asof - s.max()).days),
              monetary_value=("total_value", "sum"),
              t_first=("InvoiceDate", "min"),
              t_last=("InvoiceDate", "max"))
         .reset_index())
    s["T"] = (asof - s["t_first"]).dt.days
    s["T"] = s["T"].astype(int)
    s["recency"] = s["recency"].astype(int)
    s.loc[s["frequency"] == 0, "recency"] = 0
    return s


def _snapshot(invoices: pd.DataFrame, cfg) -> pd.Timestamp:
    return invoices["InvoiceDate"].max() + pd.Timedelta(days=cfg["snapshot"]["offset_days"])


def lifetimes_style_summary(invoices: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Build a lifetimes-compatible summary at DAY grain (one row per
    customer-day), to quantify the collapse against invoice grain."""
    cfg = cfg or load_config()
    snap = _snapshot(invoices, cfg)
    inv = invoices.copy()
    inv["CustomerID"] = inv["CustomerID"].astype(str)
    inv["day"] = inv["InvoiceDate"].dt.normalize()
    daily = (inv.groupby(["CustomerID", "day"])
             .agg(monetary_value=("total_value", "sum"))
             .reset_index())
    summary = (daily.groupby("CustomerID")
               .agg(frequency=("day", "nunique"),          # DAYS, not invoices
                    recency=("day", lambda s: (snap.normalize() - s.max()).days),
                    monetary_value=("monetary_value", "mean"),  # day-mean
                    t_first=("day", "min"),
                    t_last=("day", "max"))
               .reset_index())
    return summary


def day_collapse_report(invoices: pd.DataFrame, cfg=None) -> dict:
    """Quantify the day-collapse issue (R5): invoice grain vs day grain."""
    cfg = cfg or load_config()
    inv_sum = manual_summary_invoice_grain(invoices, cfg)
    day_sum = lifetimes_style_summary(invoices, cfg)
    merged = inv_sum.merge(day_sum, on="CustomerID", suffixes=("_inv", "_day"))

    freq_shortfall = merged["frequency_inv"] - merged["frequency_day"]
    affected = freq_shortfall > 0
    monetary_diff = merged["monetary_value_inv"] - merged["monetary_value_day"]

    report = {
        "n_customers": int(len(merged)),
        "n_customers_affected_by_collapse": int(affected.sum()),
        "frequency_shortfall_total": int(freq_shortfall.sum()),
        "max_frequency_shortfall": int(freq_shortfall.max()),
        "mean_frequency_shortfall": float(freq_shortfall.mean()),
        "monetary_day_vs_invoice_mean_diff": float(monetary_diff.mean()),
        "monetary_day_vs_invoice_pct_diff": float(
            (monetary_diff.mean() / max(1e-9, merged["monetary_value_inv"].mean())) * 100),
        "conclusion": (
            "lifetimes' day-grain summary counts purchase DAYS, not invoices. "
            f"{int(affected.sum())} customers have invoice counts above their day "
            f"counts (shortfall up to {int(freq_shortfall.max())}). We model at "
            "INVOICE grain (transaction = invoice) so RFM Frequency and holdout "
            "actuals match exactly."),
    }
    return report


def build_summary(invoices: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, dict]:
    """Return (invoice-grain summary, day-collapse report)."""
    cfg = cfg or load_config()
    summary = manual_summary_invoice_grain(invoices, cfg)
    report = day_collapse_report(invoices, cfg)
    return summary, report
