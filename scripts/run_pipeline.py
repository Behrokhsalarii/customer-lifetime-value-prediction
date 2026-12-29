"""CLI: run the full CLV pipeline end-to-end (one command, R12).

Stages: download/hash -> clean (manifest) -> features -> summary (+day-collapse)
-> models (BG/NBD + GG, penalizer sweep) -> validation (multi-origin) ->
CLV (180/365d, revenue+profit, sensitivity) -> segmentation -> export.

Run: python scripts/run_pipeline.py [--fast]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd  # noqa: E402

from clv.cleaning import clean_pipeline, investigate_extremes  # noqa: E402
from clv.clv import compute_clv_table, discount_sensitivity_table, top_tail_shares  # noqa: E402
from clv.config import REPO_ROOT, load_config, seed_everything  # noqa: E402
from clv.data import load_and_validate  # noqa: E402
from clv.export import build_export_metadata, build_scored_base, export  # noqa: E402
from clv.features import add_rfm_scores, build_cohorts, build_retention_matrix, build_rfm  # noqa: E402
from clv.models import make_bg_predictor, make_gg_predictor, penalizer_sweep, probability_alive  # noqa: E402
from clv.segment import segment_all  # noqa: E402
from clv.summary import build_summary  # noqa: E402
from clv.validation import (  # noqa: E402
    define_origins,
    gg_dependence_diagnostics,
    validate_all_origins,
    validate_gamma_gamma_spend,
)


def _save(df: pd.DataFrame, rel: str, cfg) -> str:
    path = os.path.join(REPO_ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _save_json(obj, rel: str, cfg) -> str:
    path = os.path.join(REPO_ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
    return path


def run(cfg, fast: bool = False) -> dict:
    seed_everything(cfg["random_state"] if "random_state" in cfg else 42)
    results = {}

    # 1. data
    df_raw, schema, sha = load_and_validate(cfg)
    _save_json(schema, "data/interim/schema_report.json", cfg)
    results["schema"] = schema

    # 2. cleaning
    identified, anonymous, cleaning_manifest = clean_pipeline(df_raw, cfg)
    _save_json(cleaning_manifest, "data/interim/cleaning_manifest.json", cfg)
    results["cleaning"] = cleaning_manifest
    results["extremes"] = investigate_extremes(df_raw, cfg)

    # save clean invoice table
    _save(identified, "data/interim/identified_invoices.csv", cfg)

    # 3. features
    rfm = build_rfm(identified, cfg)
    rfm, thresholds = add_rfm_scores(rfm, cfg)
    rfm["segment"] = __import__("clv.features", fromlist=["rfm_segment"]).rfm_segment(rfm)
    _save(rfm, "data/interim/rfm.csv", cfg)
    cohort, cohort_diag = build_cohorts(identified, cfg)
    _save(cohort, "data/interim/cohorts.csv", cfg)
    retention = build_retention_matrix(identified, cfg)
    _save(retention, "data/interim/retention.csv", cfg)
    results["rfm_thresholds"] = thresholds
    results["cohort_diag"] = cohort_diag

    # 4. summary + day-collapse
    summary, day_collapse = build_summary(identified, cfg)
    _save(summary, "data/interim/summary.csv", cfg)
    results["day_collapse"] = day_collapse

    # 5. models
    bg_model, bg_fit = make_bg_predictor(summary, cfg)
    gg_model, gg_fit = make_gg_predictor(summary, cfg)
    results["bg_fit"] = {"converged": bg_fit.converged, "loglike": bg_fit.loglike,
                         "params": bg_fit.params, "penalizer": bg_fit.penalizer}
    results["gg_fit"] = {"converged": gg_fit.converged, "loglike": gg_fit.loglike,
                         "params": gg_fit.params, "penalizer": gg_fit.penalizer}

    bg_sweep = penalizer_sweep(summary, "bg", cfg)
    gg_sweep = penalizer_sweep(summary, "gg", cfg)
    _save(bg_sweep, "outputs/reports/penalizer_sweep_bg.csv", cfg)
    _save(gg_sweep, "outputs/reports/penalizer_sweep_gg.csv", cfg)
    results["penalizer_sweep_bg"] = bg_sweep.to_dict(orient="records")

    # prob alive
    pal = probability_alive(bg_model, summary)
    summary = summary.assign(prob_alive=pal)

    # 6. validation
    origins = define_origins(identified, cfg)
    val_res = validate_all_origins(identified, cfg=cfg)
    _save(val_res, "outputs/reports/validation_origins.csv", cfg)
    results["validation"] = {
        "pooled_aggregate_ratio": val_res.attrs.get("pooled_aggregate_ratio"),
        "per_origin": val_res.to_dict(orient="records"),
    }
    # GG spend validation (first origin) + dependence diagnostics
    gg_vals = []
    if origins:
        gg_vals.append(validate_gamma_gamma_spend(identified, origins[0], cfg=cfg))
    results["gg_validation"] = gg_vals
    results["gg_dependence"] = gg_dependence_diagnostics(summary)

    # 7. CLV
    clv_df = compute_clv_table(summary, bg_model, gg_model, cfg)
    merged = summary[["CustomerID"]].merge(clv_df, on="CustomerID")
    _save(merged, "data/interim/clv_table.csv", cfg)
    primary_h = cfg["clv"]["horizons_days"][-1]
    primary_col = f"clv_revenue_{primary_h}d"
    results["top_tail"] = top_tail_shares(merged[primary_col], cfg["clv"]["top_tail_shares"])
    disc_sens = discount_sensitivity_table(summary, bg_model, gg_model, cfg)
    _save(disc_sens, "outputs/reports/discount_sensitivity.csv", cfg)
    results["discount_sensitivity"] = disc_sens.to_dict(orient="records")

    # 8. segmentation
    seg = segment_all(rfm, merged, primary_col, prob_alive=pd.Series(pal, index=summary["CustomerID"]), cfg=cfg)
    _save(seg["tier_summary"], "outputs/reports/clv_tier_summary.csv", cfg)
    _save(seg["rfm_x_clv"], "outputs/reports/rfm_clv_crosstab.csv", cfg)
    results["tier_summary"] = seg["tier_summary"].to_dict(orient="records")

    # 9. export (full population incl one-timers)
    scored = build_scored_base(summary, bg_model, gg_model,
                               prob_alive=pd.Series(pal, index=summary["CustomerID"]),
                               clv_df=merged, cfg=cfg)
    as_of = datetime.now(UTC).isoformat()
    metadata = build_export_metadata(cfg, schema, cleaning_manifest, bg_fit, gg_fit, sha, as_of)
    paths = export(scored, metadata, cfg)
    results["export_paths"] = paths
    results["scored_rows"] = int(len(scored))

    _save_json(results, "outputs/reports/results.json", cfg)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="slim validation budget for CI")
    args = ap.parse_args()
    cfg = load_config()
    res = run(cfg, fast=args.fast)
    print("PIPELINE COMPLETE")
    print(f"  identified customers: {res['cleaning']['identified_customers_final']}")
    print(f"  modelled revenue GBP: {res['cleaning']['modelled_revenue_gbp']:,.0f}")
    print(f"  BG converged: {res['bg_fit']['converged']}  loglik={res['bg_fit']['loglike']:.2f}")
    print(f"  GG converged: {res['gg_fit']['converged']}  loglik={res['gg_fit']['loglike']:.2f}")
    print(f"  pooled val ratio: {res['validation']['pooled_aggregate_ratio']}")
    print(f"  scored rows: {res['scored_rows']}")
    print(f"  top 1% CLV share: {res['top_tail']['top_1pct_share']:.3f}")


if __name__ == "__main__":
    main()
