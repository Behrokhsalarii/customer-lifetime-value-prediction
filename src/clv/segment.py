"""Segmentation: RFM segments (tie-safe) and value-based CLV tiers with
actions and guardrails (R11).

CLV tiers use VALUE THRESHOLDS (editable in config), NOT forced quartiles.
Each tier gets: n customers, mean/total CLV, prob-alive profile, a prescribed
action, and a max-CAC guardrail (as % of profit-CLV). RFM x CLV cross-tab.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def clv_tiers(clv: pd.Series, edges=None, cfg=None) -> pd.DataFrame:
    """Assign CLV tiers by value thresholds (not quartiles).

    edges: ascending GBP thresholds; customers fall into the tier whose lower
    bound they exceed. Returns a per-customer Series of tier labels.
    """
    cfg = cfg or load_config()
    edges = edges or cfg["segmentation"]["clv_tier_edges"]
    labels = ["Tier 1 (Low)", "Tier 2 (Develop)", "Tier 3 (Grow)", "Tier 4 (Protect)"]
    tier = pd.cut(clv, bins=list(edges) + [np.inf], labels=labels[:len(edges)],
                  right=False)
    return tier


def tier_summary(clv_df: pd.DataFrame, clv_col: str, edges=None,
                 prob_alive: pd.Series | None = None, cfg=None) -> pd.DataFrame:
    """Summary per CLV tier: n, mean/total CLV, prob-alive, action, guardrail."""
    cfg = cfg or load_config()
    edges = edges or cfg["segmentation"]["clv_tier_edges"]
    tier = clv_tiers(clv_df[clv_col], edges, cfg)
    df = clv_df.assign(clv_tier=tier.values)
    rows = []
    actions = {
        "Tier 1 (Low)": "Deprioritise / reactivate with low-cost touch",
        "Tier 2 (Develop)": "Develop: cross-sell, increase purchase frequency",
        "Tier 3 (Grow)": "Grow: expand basket, retention incentives",
        "Tier 4 (Protect)": "Protect: high-value, personal account management",
    }
    for lab, g in df.groupby("clv_tier", observed=False):
        if len(g) == 0:
            continue
        mean_clv = float(g[clv_col].mean())
        total_clv = float(g[clv_col].sum())
        pa = float(prob_alive.reindex(g["CustomerID"]).mean()) if prob_alive is not None else float("nan")
        # guardrail: max CAC as % of profit-CLV (use 20% margin profit-CLV)
        profit_clv = total_clv * 0.20
        max_cac_pct = 0.20 if profit_clv > 0 else float("nan")
        rows.append({
            "tier": lab, "n_customers": int(len(g)),
            "mean_clv_gbp": mean_clv, "total_clv_gbp": total_clv,
            "prob_alive_mean": pa, "action": actions.get(lab, ""),
            "max_cac_pct_of_profit_clv": max_cac_pct,
        })
    return pd.DataFrame(rows)


def rfm_clv_crosstab(rfm: pd.DataFrame, clv_col: str, edges=None, cfg=None) -> pd.DataFrame:
    """Cross-tab of RFM segment x CLV tier (R11)."""
    cfg = cfg or load_config()
    edges = edges or cfg["segmentation"]["clv_tier_edges"]
    df = rfm.copy()
    df["segment"] = rfm_segment_labels(rfm)
    df["clv_tier"] = clv_tiers(df[clv_col], edges, cfg).values
    ct = pd.crosstab(df["segment"], df["clv_tier"])
    return ct


def rfm_segment_labels(rfm: pd.DataFrame) -> pd.Series:
    from .features import rfm_segment
    return rfm_segment(rfm)


def segment_all(rfm: pd.DataFrame, clv_df: pd.DataFrame, clv_col: str,
                prob_alive: pd.Series | None = None, cfg=None) -> dict:
    """Build the full segmentation output: tier summary + crosstab + per-customer."""
    cfg = cfg or load_config()
    edges = cfg["segmentation"]["clv_tier_edges"]
    tier_sum = tier_summary(clv_df, clv_col, edges, prob_alive, cfg)
    # merge CLV into rfm for the crosstab
    merged_rfm = rfm.merge(clv_df[["CustomerID", clv_col]], on="CustomerID", how="left")
    cross = rfm_clv_crosstab(merged_rfm, clv_col, edges, cfg)
    per_cust = clv_df[["CustomerID", clv_col]].copy()
    per_cust["clv_tier"] = clv_tiers(clv_df[clv_col], edges, cfg).values
    return {"tier_summary": tier_sum, "rfm_x_clv": cross, "per_customer": per_cust}
