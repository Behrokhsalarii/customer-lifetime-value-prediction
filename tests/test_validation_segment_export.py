"""Tests for validation, segmentation and export. SYNTHETIC data only."""
from __future__ import annotations

from tests.fixtures.make_synthetic import make_synthetic_invoices


def _clean_invoices(df, config):
    from clv.cleaning import clean_pipeline
    df = df.rename(columns={"Customer ID": "CustomerID"})
    ident, anon, man = clean_pipeline(df, config)
    return ident


def test_define_origins_multiple(config):
    from clv.validation import define_origins
    ident = _clean_invoices(make_synthetic_invoices(seed=41), config)
    origins = define_origins(ident, config)
    assert len(origins) >= 1
    for o in origins:
        assert "calib" in o and "holdout" in o and "holdout_end" in o


def test_validate_origin_returns_metrics(config):
    from clv.validation import define_origins, validate_origin
    ident = _clean_invoices(make_synthetic_invoices(seed=42), config)
    origins = define_origins(ident, config)
    o = origins[0]
    res = validate_origin(ident, o, config)
    assert "aggregate_ratio" in res and "mae" in res and "calibration_table" in res
    assert res["n_holdout_known"] > 0


def test_segment_crosstab(config):
    from clv.clv import compute_clv_table
    from clv.features import add_rfm_scores, build_rfm
    from clv.models import fit_bg_nbd_model, fit_gg_model
    from clv.segment import segment_all
    from clv.summary import build_summary
    ident = _clean_invoices(make_synthetic_invoices(seed=43), config)
    s, _ = build_summary(ident, config)
    rfm = build_rfm(ident, config)
    rfm, _ = add_rfm_scores(rfm, config)
    bg_fitter, _ = fit_bg_nbd_model(s, 0.01)
    gg_fitter, _ = fit_gg_model(s, 0.01)
    table = compute_clv_table(s, bg_fitter, gg_fitter, config)
    result = segment_all(rfm, table, "clv_revenue_365d", cfg=config)
    assert "rfm_x_clv" in result
    assert result["rfm_x_clv"] is not None


def test_export_scored_base(config):
    from clv.clv import compute_clv_table
    from clv.export import build_scored_base
    from clv.models import fit_bg_nbd_model, fit_gg_model
    from clv.summary import build_summary
    ident = _clean_invoices(make_synthetic_invoices(seed=44), config)
    s, _ = build_summary(ident, config)
    bg_fitter, _ = fit_bg_nbd_model(s, 0.01)
    gg_fitter, _ = fit_gg_model(s, 0.01)
    table = compute_clv_table(s, bg_fitter, gg_fitter, config)
    base = build_scored_base(s, bg_fitter, gg_fitter, clv_df=table, cfg=config)
    assert "CustomerID" in base.columns
    assert "clv_revenue_365d" in base.columns
    assert "T" in base.columns
