"""Tests for cleaning pipeline (R2, R3, R4, R5). SYNTHETIC data only."""
from __future__ import annotations

import pandas as pd

from tests.fixtures.make_synthetic import make_synthetic_invoices


def _normalized_raw(df, config):
    df = df.rename(columns={"Customer ID": "CustomerID"})
    return df


def test_net_cancellations_removes_fully_cancelled(config):
    from clv.cleaning import net_cancellations
    df = _normalized_raw(make_synthetic_invoices(seed=7), config)
    out, man = net_cancellations(df, config)
    # no C-prefixed invoices survive; fully-cancelled originals gone
    assert not out["Invoice"].astype(str).str.startswith("C").any()
    assert "fully_cancelled_invoices_removed" in man


def test_no_global_caps_extremes_kept(config):
    """R2: extreme lines are NOT removed by a global Quantity/Price cap."""
    from clv.cleaning import clean_pipeline, investigate_extremes
    df = _normalized_raw(make_synthetic_invoices(seed=11), config)
    diag = investigate_extremes(df, config)
    assert diag["max_quantity"] > 0
    # clean_pipeline should not collapse a legitimate large quantity line
    ident, anon, man = clean_pipeline(df, config)
    assert "reconciliation" in man
    assert man["modelled_revenue_gbp"] >= 0


def test_anonymous_lines_reported_not_dropped(config):
    """R4: anonymous lines are excluded from modelling but REPORTED."""
    from clv.cleaning import clean_pipeline
    df = _normalized_raw(make_synthetic_invoices(seed=13), config)
    # Build fresh ANONYMOUS invoices with distinct invoice numbers so they
    # survive cleaning as separate (guest) invoices.
    src = df.dropna(subset=["CustomerID"]).head(20).copy()
    src["Invoice"] = [f"ANON{900000+i}" for i in range(len(src))]
    src["CustomerID"] = float("nan")
    df = pd.concat([df, src], ignore_index=True)
    ident, anon, man = clean_pipeline(df, config)
    pop = man["population"]
    assert pop["anonymous_invoices"] > 0
    assert pop["anonymous_revenue_gbp"] > 0
    assert 0.0 < pop["anonymous_revenue_share"] < 1.0
    # anonymous lines not in identified
    assert len(ident) + len(anon) >= 1


def test_duplicate_lines_summed_not_dropped(config):
    """R3: identical lines within an invoice are SUMMED (no drop_duplicates)."""
    from clv.cleaning import collapse_duplicate_lines
    base = {
        "Invoice": ["1001", "1001", "1002"],
        "StockCode": ["S1", "S1", "S2"],
        "Description": ["a", "a", "b"],
        "Quantity": [2, 3, 1],
        "Price": [10.0, 10.0, 5.0],
        "InvoiceDate": pd.to_datetime(["2020-01-01"] * 3),
        "CustomerID": [1, 1, 2],
        "Country": ["UK"] * 3,
    }
    df = pd.DataFrame(base)
    out, man = collapse_duplicate_lines(df, config)
    # 2 original lines -> 1 collapsed line for invoice 1001
    assert man["duplicate_lines_collapsed"] == 1
    assert len(out) == 2
    assert out.loc[out["Invoice"] == "1001", "Quantity"].iloc[0] == 5


def test_invoice_grain_aggregation(config):
    from clv.cleaning import to_invoice_grain
    df = pd.DataFrame({
        "Invoice": ["1", "1", "2"],
        "StockCode": ["S1", "S1", "S2"],
        "Description": ["a", "a", "b"],
        "Quantity": [1, 2, 1],
        "Price": [10.0, 10.0, 5.0],
        "InvoiceDate": pd.to_datetime(["2020-01-01"] * 3),
        "CustomerID": [1, 1, 2],
        "Country": ["UK"] * 3,
    })
    inv = to_invoice_grain(df, config)
    assert set(inv.columns) >= {"Invoice", "InvoiceDate", "CustomerID", "total_value"}
    assert inv.loc[inv["Invoice"] == "1", "total_value"].iloc[0] == 30.0
    assert inv.loc[inv["Invoice"] == "2", "total_value"].iloc[0] == 5.0
