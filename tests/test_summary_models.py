"""Tests for summaries, models and CLV. SYNTHETIC data only."""
from __future__ import annotations

import pandas as pd

from tests.fixtures.make_synthetic import make_synthetic_invoices


def _clean_invoices(df, config):
    from clv.cleaning import clean_pipeline
    df = df.rename(columns={"Customer ID": "CustomerID"})
    ident, anon, man = clean_pipeline(df, config)
    return ident


def _summary(df, config):
    from clv.summary import build_summary
    s, report = build_summary(df, config)
    return s, report


def test_summary_has_T_and_invariants(config):
    from clv.summary import build_summary
    ident = _clean_invoices(make_synthetic_invoices(seed=31), config)
    s, report = build_summary(ident, config)
    assert {"CustomerID", "frequency", "recency", "monetary_value", "T"} <= set(s.columns)
    assert (s["T"] >= 0).all()
    assert (s["recency"] >= 0).all()
    # recency forced to 0 where frequency == 0
    zero = s[s["frequency"] == 0]
    assert (zero["recency"] == 0).all()


def test_day_collapse_report(config):
    from clv.summary import build_summary
    ident = _clean_invoices(make_synthetic_invoices(seed=32), config)
    s, report = build_summary(ident, config)
    assert "n_customers_affected_by_collapse" in report
    assert "conclusion" in report


def test_asof_summary_uses_origin(config):
    """asof summary: T is measured AT the origin, not the global snapshot."""
    from clv.summary import manual_summary_invoice_grain
    ident = _clean_invoices(make_synthetic_invoices(seed=33), config)
    snap = ident["InvoiceDate"].max()
    origin = snap - pd.Timedelta(days=100)
    s_asof = manual_summary_invoice_grain(ident, config, asof=origin)
    s_full = manual_summary_invoice_grain(ident, config)
    # T at origin must be <= T at snapshot for every customer
    m = s_asof.merge(s_full, on="CustomerID", suffixes=("_o", "_f"))
    assert (m["T_o"] <= m["T_f"] + 1).all()


def test_fit_bg_and_gg_on_synthetic(config):
    from clv.models import fit_bg_nbd, fit_gamma_gamma
    ident = _clean_invoices(make_synthetic_invoices(seed=34), config)
    s, _ = _summary(ident, config)
    bg = fit_bg_nbd(s, 0.01, origin="test")
    gg = fit_gamma_gamma(s, 0.01, origin="test")
    # at least one should converge on a reasonable synthetic sample
    assert bg.converged or gg.converged
    assert bg.loglike != float("-inf") or not bg.converged


def test_penalizer_sweep_and_choose(config):
    from clv.models import choose_penalizer, penalizer_sweep
    ident = _clean_invoices(make_synthetic_invoices(seed=35), config)
    s, _ = _summary(ident, config)
    sweep = penalizer_sweep(s, "bg", config)
    assert {"penalizer", "converged", "loglike"} <= set(sweep.columns)
    pen = choose_penalizer(sweep, config)
    assert pen in list(sweep["penalizer"])


def test_clv_nonzero_and_bounded(config):
    """R10: CLV is non-negative, non-zero, and margins scale correctly."""
    from clv.clv import compute_clv_table
    from clv.models import fit_bg_nbd_model, fit_gg_model
    ident = _clean_invoices(make_synthetic_invoices(seed=36), config)
    s, _ = _summary(ident, config)
    bg_fitter, _ = fit_bg_nbd_model(s, 0.01)
    gg_fitter, _ = fit_gg_model(s, 0.01)
    table = compute_clv_table(s, bg_fitter, gg_fitter, config)
    assert "clv_revenue_365d" in table.columns
    assert (table["clv_revenue_365d"] >= 0).all()
    assert (table["clv_revenue_365d"] > 0).any()
    # profit margins are monotone in margin (0 <= 20% <= 40% of revenue)
    assert (table["clv_profit_0pct_365d"] <= table["clv_profit_20pct_365d"]).all()
    assert (table["clv_profit_20pct_365d"] <= table["clv_profit_40pct_365d"]).all()


def test_monthly_rate_compounding(config):
    from clv.clv import monthly_rate
    r = monthly_rate(0.06)
    assert abs((1 + r) ** 12 - 1.06) < 1e-9
