"""Export: the full-population scored customer base + export metadata.

R6/R12: the scored export contains EVERY identified customer (including
one-timers, with their predicted repeat purchases and CLV computed under the
stated shrinkage convention). A dropped/excluded manifest with reasons is
emitted. export_metadata.json records as-of date, BG/GG params, git sha and
config hash.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

import pandas as pd

from .config import load_config


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def config_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def build_scored_base(summary: pd.DataFrame, bg_model, gg_model=None,
                      prob_alive=None, clv_df: pd.DataFrame | None = None,
                      cfg=None) -> pd.DataFrame:
    """Assemble the full scored base (every identified customer)."""
    cfg = cfg or load_config()
    base = summary[["CustomerID", "frequency", "recency", "monetary_value",
                    "t_first", "t_last", "T"]].copy()
    if prob_alive is not None:
        base["prob_alive"] = prob_alive.reindex(base["CustomerID"]).values
    # expected purchases at 90/180/365 days
    for t in [90, 180, 365]:
        base[f"expected_purchases_{t}d"] = bg_model.conditional_expected_number_of_purchases_up_to_time(
            t, base["frequency"].to_numpy(), base["recency"].to_numpy(),
            base["T"].to_numpy())
    if clv_df is not None:
        for col in clv_df.columns:
            if col != "CustomerID":
                base[col] = clv_df.set_index("CustomerID").reindex(base["CustomerID"])[col].values
    return base


def build_export_metadata(cfg, schema_report, cleaning_manifest, bg_fit, gg_fit,
                          sha256, as_of) -> dict:
    return {
        "as_of": as_of,
        "model": "BG/NBD + Gamma-Gamma (probabilistic CLV)",
        "version": "1.0.0",
        "git_sha": git_sha(),
        "config_hash": config_hash(cfg),
        "data_sha256": sha256,
        "snapshot_date": str(schema_report.get("date_max", "")),
        "identified_customers": int(cleaning_manifest["identified_customers_final"]),
        "modelled_revenue_gbp": float(cleaning_manifest["modelled_revenue_gbp"]),
        "population_caveat": "All results describe IDENTIFIED customers only "
                             "(anonymous/guest lines reported in the cleaning manifest, "
                             "excluded from modelling).",
        "bg_nbd_params": bg_fit.params if bg_fit else {},
        "bg_nbd_converged": bg_fit.converged if bg_fit else False,
        "gg_params": gg_fit.params if gg_fit else {},
        "gg_converged": gg_fit.converged if gg_fit else False,
    }


def export(scored_base: pd.DataFrame, metadata: dict, cfg=None) -> dict:
    """Write the scored CSV + metadata JSON; return paths."""
    cfg = cfg or load_config()
    # repo root is two levels up from src/clv/export.py
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(repo_root, cfg["paths"]["outputs_dir"])
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "scored_customers.csv")
    json_path = os.path.join(out_dir, "export_metadata.json")
    scored_base.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)
    return {"scored_csv": csv_path, "metadata_json": json_path}
