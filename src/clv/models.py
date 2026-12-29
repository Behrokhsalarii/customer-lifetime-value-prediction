"""Model wrappers: BG/NBD + Gamma-Gamma with fit logging, penalizer sweep,
and prediction. Uses lifetimes 0.11.3 class-based fitters.

R6: BG/NBD is fit on the FULL identified population (frequency=0 included,
with recency forced to 0 per the BG/NBD data requirement). The freq>0
restriction applies ONLY to Gamma-Gamma fitting and observed repeat-spend.
R8: Gamma-Gamma is fit on calibration repeaters only.
R9: No global warnings suppression; every fit logs convergence status,
parameter estimates and log-likelihood. A ConvergenceError is caught,
retried under the sweep, and reported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import ConvergenceError

from .config import load_config


@dataclass
class FitResult:
    name: str
    converged: bool
    loglike: float
    params: dict
    penalizer: float
    error: str = ""
    origin: str = "full"


def winsorize_frequency(frequency, q: float = 0.99):
    """Cap extreme purchase frequencies at the q-th quantile (numerical
    stability for the BG/NBD MLE).

    BG/NBD's likelihood has no closed form and the scipy optimizer can
    diverge on very high purchase counts (e.g. wholesale/B2B customers with
    100+ invoices over a 2-year window). Capping frequency at a high quantile
    keeps the fit stable without discarding customers; the cap and the share
    of customers affected are logged so the choice is transparent and
    reproducible. This is a numerical-stability transform, NOT an outlier
    removal rule (R2 remains satisfied: no IQR-based row deletion).

    Returns (winsorized_array, cap_value, n_capped).
    """
    arr = np.asarray(frequency, dtype=float)
    if arr.size == 0 or np.all(arr <= 0):
        return arr, float("inf"), 0
    cap = float(np.quantile(arr, q))
    if not np.isfinite(cap) or cap <= 0:
        return arr, float("inf"), 0
    capped = np.minimum(arr, cap)
    n_capped = int((arr > cap).sum())
    return capped, cap, n_capped


def _safe_fit_bg(frequency, recency, T, penalizer: float, origin: str) -> FitResult:
    fitter = BetaGeoFitter()
    fitter.penalizer_coef = penalizer
    f_arr, cap, n_capped = winsorize_frequency(frequency)
    try:
        fitter.fit(f_arr, np.asarray(recency, dtype=float), np.asarray(T, dtype=float))
        params = {k: float(v) for k, v in fitter.params_.items()}
        loglik = float(fitter._negative_log_likelihood_)
        res = FitResult("BG/NBD", True, loglik, params, penalizer, origin=origin)
        # stash the winsorization detail for logging
        res.params = {**params, "freq_cap": cap, "freq_n_capped": n_capped}
        return res
    except ConvergenceError as e:
        return FitResult("BG/NBD", False, float("-inf"), {}, penalizer,
                         error=f"ConvergenceError: {e}", origin=origin)
    except Exception as e:
        return FitResult("BG/NBD", False, float("-inf"), {}, penalizer,
                         error=f"{type(e).__name__}: {e}", origin=origin)


def _safe_fit_gg(frequency, monetary_value, penalizer: float, origin: str) -> FitResult:
    fitter = GammaGammaFitter()
    fitter.penalizer_coef = penalizer
    try:
        fitter.fit(frequency, monetary_value)
        params = {k: float(v) for k, v in fitter.params_.items()}
        loglik = float(fitter._negative_log_likelihood_)
        return FitResult("Gamma-Gamma", True, loglik, params, penalizer, origin=origin)
    except ConvergenceError as e:
        return FitResult("Gamma-Gamma", False, float("-inf"), {}, penalizer,
                         error=f"ConvergenceError: {e}", origin=origin)
    except Exception as e:
        return FitResult("Gamma-Gamma", False, float("-inf"), {}, penalizer,
                         error=f"{type(e).__name__}: {e}", origin=origin)


def fit_bg_nbd(summary: pd.DataFrame, penalizer: float = 0.0,
               origin: str = "full") -> FitResult:
    """Fit BG/NBD on the full population (freq=0 included, R6)."""
    return _safe_fit_bg(summary["frequency"].to_numpy(), summary["recency"].to_numpy(),
                        summary["T"].to_numpy(), penalizer, origin)


def fit_gamma_gamma(summary: pd.DataFrame, penalizer: float = 0.0,
                    origin: str = "full") -> FitResult:
    """Fit Gamma-Gamma on REPEATERS only (freq>0, R6/R8).

    GG requires strictly-positive monetary_value; repeaters with net-negative
    or zero spend (e.g. unmatched credits) are excluded from the fit and
    counted (logged rule).
    """
    rep = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)]
    if len(rep) < 3:
        return FitResult("Gamma-Gamma", False, float("-inf"), {}, penalizer,
                         error="not enough positive-spend repeaters to fit Gamma-Gamma",
                         origin=origin)
    return _safe_fit_gg(rep["frequency"].to_numpy(), rep["monetary_value"].to_numpy(),
                        penalizer, origin)


def penalizer_sweep(summary: pd.DataFrame, which: str = "bg", cfg=None) -> pd.DataFrame:
    """Sweep penalizer over the configured grid, logging every fit (R9)."""
    cfg = cfg or load_config()
    grid = cfg["models"]["penalizer_sweep"]
    rows = []
    for p in grid:
        res = fit_bg_nbd(summary, p) if which == "bg" else fit_gamma_gamma(summary, p)
        row = {"model": "BG/NBD" if which == "bg" else "Gamma-Gamma",
               "penalizer": p, "converged": res.converged,
               "loglike": res.loglike, "error": res.error}
        row.update({k: v for k, v in res.params.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def choose_penalizer(sweep: pd.DataFrame, cfg=None) -> float:
    """Pick penalizer by the configured rule (R9)."""
    cfg = cfg or load_config()
    conv = sweep[sweep["converged"]]
    if conv.empty:
        return float(sweep["penalizer"].iloc[0])
    return float(conv.sort_values(["loglike", "penalizer"],
                                  ascending=[False, True]).iloc[0]["penalizer"])


def fit_bg_nbd_model(summary: pd.DataFrame, penalizer: float,
                     origin: str = "full") -> tuple[BetaGeoFitter, FitResult]:
    """Fit and return (fitter, fit_result)."""
    fitter = BetaGeoFitter()
    fitter.penalizer_coef = penalizer
    try:
        fitter.fit(summary["frequency"].to_numpy(), summary["recency"].to_numpy(),
                   summary["T"].to_numpy())
        res = FitResult("BG/NBD", True, float(fitter._negative_log_likelihood_),
                        {k: float(v) for k, v in fitter.params_.items()},
                        penalizer, origin=origin)
    except ConvergenceError as e:
        res = FitResult("BG/NBD", False, float("-inf"), {}, penalizer,
                        error=f"ConvergenceError: {e}", origin=origin)
    return fitter, res


def fit_gg_model(summary: pd.DataFrame, penalizer: float,
                 origin: str = "full") -> tuple[GammaGammaFitter, FitResult]:
    """Fit Gamma-Gamma on positive-spend repeaters and return (fitter, result)."""
    rep = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)]
    fitter = GammaGammaFitter()
    fitter.penalizer_coef = penalizer
    try:
        fitter.fit(rep["frequency"].to_numpy(), rep["monetary_value"].to_numpy())
        res = FitResult("Gamma-Gamma", True, float(fitter._negative_log_likelihood_),
                        {k: float(v) for k, v in fitter.params_.items()},
                        penalizer, origin=origin)
    except ConvergenceError as e:
        res = FitResult("Gamma-Gamma", False, float("-inf"), {}, penalizer,
                        error=f"ConvergenceError: {e}", origin=origin)
    return fitter, res


def make_bg_predictor(summary: pd.DataFrame, cfg=None) -> tuple[BetaGeoFitter, FitResult]:
    """Fit BG/NBD with the chosen penalizer and return (fitter, fit_result)."""
    cfg = cfg or load_config()
    sweep = penalizer_sweep(summary, "bg", cfg)
    pen = choose_penalizer(sweep, cfg)
    return fit_bg_nbd_model(summary, pen)


def make_gg_predictor(summary: pd.DataFrame, cfg=None) -> tuple[GammaGammaFitter, FitResult]:
    """Fit Gamma-Gamma on repeaters with the chosen penalizer."""
    cfg = cfg or load_config()
    sweep = penalizer_sweep(summary, "gg", cfg)
    pen = choose_penalizer(sweep, cfg)
    return fit_gg_model(summary, pen)


def expected_purchases(fitter, summary: pd.DataFrame, t: int) -> np.ndarray:
    """Expected number of transactions in the next t days per customer."""
    return fitter.conditional_expected_number_of_purchases_up_to_time(
        t, summary["frequency"].to_numpy(), summary["recency"].to_numpy(),
        summary["T"].to_numpy())


def probability_alive(fitter, summary: pd.DataFrame) -> np.ndarray:
    """Probability each customer is still alive (latent, no-reactivation caveat)."""
    return fitter.conditional_probability_alive(
        summary["frequency"].to_numpy(), summary["recency"].to_numpy(),
        summary["T"].to_numpy())


def gg_conditional_spend(fitter, frequency, monetary_value) -> np.ndarray:
    """Gamma-Gamma conditional expected average spend per transaction."""
    return fitter.conditional_expected_average_profit(frequency, monetary_value)
