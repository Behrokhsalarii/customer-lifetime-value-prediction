"""CLV: chunked discounted expected future value at 180d / 365d (R10).

For each customer:
    CLV = sum over monthly chunks t of
          E[transactions in chunk] * E[spend per transaction] * margin
          / (1 + r_monthly)^t

- E[transactions] comes from the BG/NBD expected-purchases curve.
- E[spend per transaction] comes from Gamma-Gamma (posterior, shrunk to the
  population prior for one-timers under a stated convention, R6).
- revenue-CLV uses margin=0; profit-CLV uses the configured contribution margin.
- Horizons are labelled in REAL DAYS (180/365), NOT 360d-as-12-months.
- The discounting convention (chunked monthly, monthly rate) is documented in
  METHODOLOGY.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def monthly_rate(annual: float) -> float:
    """Convert an annual discount rate to a monthly rate (compounded)."""
    return (1.0 + annual) ** (1.0 / 12.0) - 1.0


def expected_purchases_curve(model, summary: pd.DataFrame, horizon_days: int,
                             step_days: int = 30) -> np.ndarray:
    """Cumulative expected purchases at each chunk boundary (0..horizon).

    The same frequency winsorization used for fitting is applied here (at the
    0.99 quantile of this summary) so the prediction inputs are numerically
    consistent with the fitted likelihood.
    """
    cap = float(np.quantile(summary["frequency"].to_numpy(), 0.99))
    freq = np.minimum(summary["frequency"].to_numpy(), cap)
    rec = summary["recency"].to_numpy()
    T = summary["T"].to_numpy()
    edges = np.arange(0, horizon_days + 1, step_days)
    cum = []
    for e in edges:
        cum.append(model.conditional_expected_number_of_purchases_up_to_time(
            int(e), freq, rec, T))
    return np.array(cum)  # shape (n_chunks+1, n_customers)


def expected_spend_per_customer(summary: pd.DataFrame, gg_model=None,
                                cfg=None) -> np.ndarray:
    """Expected spend per transaction per customer (GG posterior, shrunk).

    For repeaters: GG conditional expected average profit. For one-timers
    (freq=0): the GG posterior is undefined, so we shrink to the population
    prior mean of repeater monetary value (stated convention, R6).
    """
    cfg = cfg or load_config()
    s = summary.copy()
    rep_mask = (s["frequency"] > 0) & (s["monetary_value"] > 0)
    spend = np.zeros(len(s))
    if gg_model is not None and rep_mask.any():
        rep = s[rep_mask]
        spend[rep_mask.to_numpy()] = gg_model.conditional_expected_average_profit(
            rep["frequency"].to_numpy(), rep["monetary_value"].to_numpy())
        prior = float(rep["monetary_value"].mean())
    else:
        prior = float(s.loc[s["monetary_value"] > 0, "monetary_value"].mean())
    # one-timers AND repeaters with non-positive spend shrink to the prior
    spend[~rep_mask.to_numpy()] = prior
    return spend


def compute_clv(summary: pd.DataFrame, bg_model, gg_model=None, horizon_days: int = 365,
                discount_annual: float = 0.06, margin: float = 0.0,
                step_days: int = 30, cfg=None) -> pd.Series:
    """Compute chunked discounted CLV per customer.

    Returns a Series indexed by CustomerID with the CLV in GBP.
    """
    cfg = cfg or load_config()
    r_m = monthly_rate(discount_annual)
    n_chunks = int(round(horizon_days / step_days))
    # cumulative expected purchases at each chunk edge
    cum = expected_purchases_curve(bg_model, summary, horizon_days, step_days)
    # expected purchases IN each chunk = diff of cumulative
    chunk_purchases = np.diff(cum, axis=0)  # shape (n_chunks, n_customers)
    spend = expected_spend_per_customer(summary, gg_model, cfg)
    # discount factor per chunk (end-of-chunk)
    df_chunk = 1.0 / ((1.0 + r_m) ** np.arange(1, n_chunks + 1))

    # CLV = sum_t chunk_purchases[t] * spend * margin / df
    clv = np.zeros(len(summary))
    for t in range(n_chunks):
        clv += chunk_purchases[t] * spend * margin * df_chunk[t]
    return pd.Series(clv, index=summary["CustomerID"].values, name=f"clv_{horizon_days}d")


def compute_clv_table(summary: pd.DataFrame, bg_model, gg_model=None, cfg=None) -> pd.DataFrame:
    """Compute revenue-CLV and profit-CLV for each horizon and margin scenario."""
    cfg = cfg or load_config()
    horizons = cfg["clv"]["horizons_days"]
    default_disc = cfg["clv"]["discount_annual"]
    default_margins = cfg["clv"]["margin_scenarios"]
    out = summary[["CustomerID"]].copy()
    for h in horizons:
        # revenue-CLV at default discount: margin=1.0 means FULL revenue
        # Assign by position (.values) to avoid index-alignment NaNs.
        out[f"clv_revenue_{h}d"] = compute_clv(summary, bg_model, gg_model, h,
                                              default_disc, 1.0, cfg=cfg).values
    # profit-CLV at default discount for each margin scenario, primary horizon
    h0 = horizons[-1]
    for m in default_margins:
        out[f"clv_profit_{int(m*100)}pct_{h0}d"] = compute_clv(
            summary, bg_model, gg_model, h0, default_disc, m, cfg=cfg).values
    return out


def discount_sensitivity_table(summary: pd.DataFrame, bg_model, gg_model=None,
                               cfg=None) -> pd.DataFrame:
    """CLV total under each discount rate, for each horizon."""
    cfg = cfg or load_config()
    horizons = cfg["clv"]["horizons_days"]
    discounts = cfg["clv"]["discount_sensitivities"]
    rows = []
    for h in horizons:
        row = {"horizon_days": h}
        for r in discounts:
            # revenue-CLV: margin=1.0 (full revenue), varies the discount rate
            clv = compute_clv(summary, bg_model, gg_model, h, r, 1.0, cfg=cfg)
            row[f"total_revenue_CLV_disc_{int(r*100)}pct"] = float(clv.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def top_tail_shares(clv: pd.Series, shares=None) -> dict:
    """Report the share of total CLV held by the top 1%/10% of customers."""
    shares = shares or [0.01, 0.10]
    s = clv.sort_values(ascending=False)
    total = float(s.sum())
    out = {"total_clv_gbp": total}
    for sh in shares:
        k = max(1, int(round(len(s) * sh)))
        out[f"top_{int(sh*100)}pct_share"] = float(s.iloc[:k].sum() / total) if total else 0.0
    return out
