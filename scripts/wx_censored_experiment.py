"""Predeclared censored-likelihood spread experiment on Jun-Sep 2026 weather data.

Protocol (frozen before September 2026, zero tuning):
- Shared mean (`bias_mu`): lane D past-only station/kind/slot model bias correction
  (trailing 45 release days, shrinkage 6, respecting 4-day + release-time embargo),
  with `fit_day = min(day, FREEZE_DAY)` so zero September labels ever enter mean or spread.
- Spread Model A (`censored`): log_sd = alpha_{kind, slot} + beta_{site, kind},
  fitted by L-BFGS-B minimizing exact censored interval NLL over ALL eligible pre-freeze
  resolved winners (including open-tail winners) + predeclared L2 prior.
- Spread Model B (`finite_only`): IDENTICAL `bias_mu`, parameterization, L2 prior, bounds,
  and interval NLL, fitted ONLY on finite-bin pre-freeze winners (excluding open-tail winners).
- Reference (`d_bias_ref`): exact lane D moment-based finite-bin `bias_sd`, frozen at FREEZE_DAY.

Evaluates on frozen September diagnostic (2026-09-01..2026-09-30) with whole-date cluster
bootstrap uncertainty, per-city/per-date coverage ledger, and strict bin probability checks.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr

START = dt.date(2026, 6, 1)
FREEZE_DATE = dt.date(2026, 9, 1)
DEV_END = dt.date(2026, 9, 30)
FREEZE_DAY = (FREEZE_DATE - START).days  # 92

KEY = ["city", "kind", "local_date"]
GROUP = KEY + ["slot"]

# Predeclared spread model hyperparameters (identical for censored & finite_only; zero tuning).
PRIOR_LOG_SD = math.log(2.0)
LAMBDA_BASE = 1.0
LAMBDA_SITE = 6.0
ALPHA_BOUNDS = (math.log(0.5), math.log(10.0))
BETA_BOUNDS = (-2.0, 2.0)
SD_MIN = 0.5
SD_MAX = 10.0

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
BOOTSTRAP_ITERS = 10_000
BOOTSTRAP_SEED = 20260930


def bin_thresholds_c(lo: np.ndarray, hi: np.ndarray, unit: np.ndarray, tenths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact lane D Celsius bin boundaries L, U matching bench/weather_edge/forecast/bins.py."""
    fahrenheit = np.asarray(unit) == "F"
    tenths_b = np.asarray(tenths, dtype=bool)

    def _edge(n: np.ndarray) -> np.ndarray:
        n_f = np.asarray(n, dtype=float)
        with np.errstate(invalid="ignore"):
            tick = np.where(fahrenheit, np.ceil((50.0 * (n_f - 32.0) - 25.0) / 9.0), 10.0 * n_f - 5.0)
            direct = np.where(fahrenheit, (n_f - 0.5 - 32.0) / 1.8, n_f - 0.5)
            out = np.where(tenths_b, (tick - 0.5) / 10.0, direct)
        return np.where(np.isinf(n_f), n_f, out)

    lo_val = np.nan_to_num(np.asarray(lo, dtype=float), nan=-np.inf)
    hi_val = np.nan_to_num(np.asarray(hi, dtype=float), nan=np.inf) + 1.0
    return _edge(lo_val), _edge(hi_val)


def mass(mu: np.ndarray, sd: np.ndarray, lo: np.ndarray, hi: np.ndarray, unit: np.ndarray, tenths: np.ndarray) -> np.ndarray:
    """Exact copy of lane D bins.mass(mu, sd, lo, hi, unit, tenths)."""
    L, U = bin_thresholds_c(lo, hi, unit, tenths)
    mu_a = np.asarray(mu, dtype=float)
    sd_a = np.asarray(sd, dtype=float)
    a = np.where(np.isneginf(L), -np.inf, (L - mu_a) / sd_a)
    b = np.where(np.isposinf(U), np.inf, (U - mu_a) / sd_a)
    return np.where(a > 0.0, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))


def log_mass_and_dlogsd(
    mu: np.ndarray,
    log_sd: np.ndarray,
    L: np.ndarray,
    U: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Numerically exact log P(L <= X <= U) and d(log P)/d(log_sd) for finite and open intervals."""
    sd = np.exp(log_sd)
    is_lo_inf = np.isneginf(L)
    is_hi_inf = np.isposinf(U)
    a = np.where(is_lo_inf, -np.inf, (L - mu) / sd)
    b = np.where(is_hi_inf, np.inf, (U - mu) / sd)

    log_p = np.empty_like(mu, dtype=float)
    dlogp = np.empty_like(mu, dtype=float)

    # Case 1: lower open tail (-inf, U] -> P = Phi(b)
    m_low = is_lo_inf & (~is_hi_inf)
    if np.any(m_low):
        bm = b[m_low]
        lp = log_ndtr(bm)
        # d(log Phi(b))/d(log_sd) = -b * phi(b) / Phi(b)
        log_ratio = -0.5 * bm * bm - LOG_SQRT_2PI - lp
        ratio = np.where(log_ratio > -700.0, np.exp(np.minimum(log_ratio, 700.0)), 0.0)
        log_p[m_low] = lp
        dlogp[m_low] = -bm * ratio

    # Case 2: upper open tail [L, +inf) -> P = 1 - Phi(a) = Phi(-a)
    m_high = (~is_lo_inf) & is_hi_inf
    if np.any(m_high):
        am = a[m_high]
        lp = log_ndtr(-am)
        # d(log Phi(-a))/d(log_sd) = +a * phi(a) / Phi(-a)
        log_ratio = -0.5 * am * am - LOG_SQRT_2PI - lp
        ratio = np.where(log_ratio > -700.0, np.exp(np.minimum(log_ratio, 700.0)), 0.0)
        log_p[m_high] = lp
        dlogp[m_high] = am * ratio

    # Case 3: finite interval [L, U] -> P = Phi(b) - Phi(a)
    m_fin = (~is_lo_inf) & (~is_hi_inf)
    if np.any(m_fin):
        af = a[m_fin]
        bf = b[m_fin]
        # Compute log(Phi(b) - Phi(a)) stably in both tails and center.
        pos = af > 0.0
        lpa = np.empty_like(af)
        # For a > 0: Phi(b) - Phi(a) = Phi(-a) - Phi(-b) = Phi(-a) * (1 - exp(log_ndtr(-b) - log_ndtr(-a)))
        if np.any(pos):
            la = log_ndtr(-af[pos])
            lb = log_ndtr(-bf[pos])
            diff = np.minimum(lb - la, -1e-16)
            lpa[pos] = la + np.log(-np.expm1(diff))
        # For a <= 0 & b < 0: Phi(b) - Phi(a) = Phi(b) * (1 - exp(log_ndtr(a) - log_ndtr(b)))
        neg = (~pos) & (bf < 0.0)
        if np.any(neg):
            la = log_ndtr(af[neg])
            lb = log_ndtr(bf[neg])
            diff = np.minimum(la - lb, -1e-16)
            lpa[neg] = lb + np.log(-np.expm1(diff))
        # Straddling zero (a <= 0 <= b): direct ndtr(b) - ndtr(a) is well-conditioned (>= ~0.0)
        mid = (~pos) & (~neg)
        if np.any(mid):
            lpa[mid] = np.log(np.maximum(ndtr(bf[mid]) - ndtr(af[mid]), 1e-300))

        # Derivative: (a * phi(a) - b * phi(b)) / P
        # Compute each term stably in log space: a * exp(log_phi(a) - log_p) - b * exp(log_phi(b) - log_p)
        log_ra = -0.5 * af * af - LOG_SQRT_2PI - lpa
        log_rb = -0.5 * bf * bf - LOG_SQRT_2PI - lpa
        term_a = np.where(log_ra > -700.0, af * np.exp(np.minimum(log_ra, 700.0)), 0.0)
        term_b = np.where(log_rb > -700.0, bf * np.exp(np.minimum(log_rb, 700.0)), 0.0)

        log_p[m_fin] = lpa
        dlogp[m_fin] = term_a - term_b

    # Case 4: (-inf, +inf) degenerate (should never occur in valid bins)
    m_all = is_lo_inf & is_hi_inf
    if np.any(m_all):
        log_p[m_all] = 0.0
        dlogp[m_all] = 0.0

    return log_p, dlogp


def moments(d: pd.DataFrame, error: np.ndarray, keys: list[str], window: int | None = None) -> np.ndarray:
    """Exact copy of lane D models.moments: sum eligible errors by release day up to fit_day."""
    out = np.zeros((len(d), error.shape[1], 3), dtype=float)
    ready_vals = d["ready"].to_numpy(dtype=float)
    fit_day_vals = d["fit_day"].to_numpy(dtype=float)
    for idx in d.groupby(keys, sort=False).indices.values():
        hist = idx[np.isfinite(ready_vals[idx])]
        hist = hist[np.argsort(ready_vals[hist], kind="mergesort")]
        release = ready_vals[hist]
        vals = error[hist]
        stat = np.stack([np.isfinite(vals), np.nan_to_num(vals), np.nan_to_num(vals) ** 2], axis=-1)
        totals = np.concatenate([np.zeros((1, error.shape[1], 3), dtype=float), stat.cumsum(axis=0)], axis=0)
        cutoff = fit_day_vals[idx]
        out[idx] = totals[np.searchsorted(release, cutoff, side="right")]
        if window:
            out[idx] -= totals[np.searchsorted(release, cutoff - window, side="right")]
    return out.transpose(2, 0, 1)


def prepare_panel(feat: pd.DataFrame, cat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Join features to winning bin labels & release timing, preserving open-tail winners."""
    feat = feat.copy()
    cat = cat.copy()

    # Enforce strict Jun-Sep seal inside the experiment as well.
    feat["local_date"] = pd.to_datetime(feat["local_date"]).dt.date
    cat["local_date"] = pd.to_datetime(cat["local_date"]).dt.date
    if feat["local_date"].min() < START or feat["local_date"].max() > DEV_END:
        raise ValueError("Feature dates outside 2026-06-01..2026-09-30")
    if cat["local_date"].min() < START or cat["local_date"].max() > DEV_END:
        raise ValueError("Catalogue dates outside 2026-06-01..2026-09-30")

    if "available" not in cat.columns:
        cat["available"] = cat.groupby(KEY)["close_utc"].transform("max") + pd.Timedelta(days=1)
    cat["available"] = pd.to_datetime(cat["available"], utc=True)
    feat["as_of_utc"] = pd.to_datetime(feat["as_of_utc"], utc=True)

    winners = cat.loc[cat["winner"] == True, KEY + ["site", "unit", "lo", "hi", "rule_family", "available"]].copy()
    if winners.duplicated(KEY).any():
        raise ValueError("Duplicate winning bins per event")

    winners = winners.rename(columns={"lo": "win_lo", "hi": "win_hi"})
    winners["is_open_tail"] = winners["win_lo"].isna() | winners["win_hi"].isna()
    winners["tenths"] = winners["rule_family"].isin(["routine_metar", "hko"])

    mid = (winners["win_lo"] + winners["win_hi"]) / 2.0
    winners["observed"] = np.where(
        winners["is_open_tail"],
        np.nan,
        np.where(winners["unit"] == "F", (mid - 32.0) / 1.8, mid),
    )

    m_cols = sorted(c for c in feat.columns if c.startswith("m_") and feat[c].notna().any())
    d = feat.merge(winners, how="inner", on=KEY + ["site"], validate="m:1")
    d = d.sort_values(GROUP).reset_index(drop=True)

    day_ts = pd.to_datetime(d["local_date"], utc=True)
    d["day"] = (day_ts - pd.Timestamp(START, tz="UTC")).dt.days.astype(int)
    # CRITICAL FREEZE: no outcome with ready > FREEZE_DAY (92) enters any September fit!
    d["fit_day"] = np.minimum(d["day"], FREEZE_DAY)
    ready_sec = (d["available"] - pd.Timestamp(START, tz="UTC") - pd.Timedelta(hours=5)).dt.total_seconds()
    d["ready"] = np.maximum(d["day"] + 4, np.floor(ready_sec / 86400.0) + 3)

    # Compute exact lane D past-only bias_mu and D's moment-based finite-bin bias_sd reference.
    keys = ["site", "kind", "slot"]
    y = d["observed"].to_numpy(dtype=float)[:, None]
    temp = d[m_cols].to_numpy(dtype=float)
    d["raw_mu"] = np.nanmean(temp, axis=1)
    err = y - d[["raw_mu"]].to_numpy(dtype=float)

    n_raw, _, sq_raw = moments(d, err, ["kind", "slot"])
    d["raw_sd"] = np.sqrt((sq_raw[:, 0] + 80.0) / (n_raw[:, 0] + 20.0))

    n_m, total_m, _ = moments(d, y - temp, keys, window=45)
    adjusted = temp + total_m / (n_m + 6.0)
    d["bias_mu"] = np.nanmean(adjusted, axis=1)

    n_b, total_b, sq_b = moments(d, err, keys, window=45)
    d["d_bias_sd"] = np.sqrt(
        np.maximum(
            0.35,
            (sq_b[:, 0] + 12.0 * d["raw_sd"].to_numpy() ** 2) / (n_b[:, 0] + 12.0)
            - (total_b[:, 0] / (n_b[:, 0] + 12.0)) ** 2,
        )
    )
    return d, cat, m_cols


def fit_interval_spread(train_df: pd.DataFrame, ks_levels: list[tuple[str, int]], sk_levels: list[tuple[str, str]]) -> dict[str, Any]:
    """Fit log_sd = alpha_{kind, slot} + beta_{site, kind} by exact censored interval NLL."""
    ks_map = {k: i for i, k in enumerate(ks_levels)}
    sk_map = {k: i for i, k in enumerate(sk_levels)}

    ks_idx = np.array([ks_map[(k, int(s))] for k, s in zip(train_df["kind"], train_df["slot"])], dtype=int)
    sk_idx = np.array([sk_map[(st, k)] for st, k in zip(train_df["site"], train_df["kind"])], dtype=int)

    n_ks = len(ks_levels)
    n_sk = len(sk_levels)

    mu = train_df["bias_mu"].to_numpy(dtype=float)
    L, U = bin_thresholds_c(
        train_df["win_lo"].to_numpy(dtype=float),
        train_df["win_hi"].to_numpy(dtype=float),
        train_df["unit"].to_numpy(),
        train_df["tenths"].to_numpy(dtype=bool),
    )

    theta0 = np.concatenate([np.full(n_ks, PRIOR_LOG_SD), np.zeros(n_sk)])
    bounds = [ALPHA_BOUNDS] * n_ks + [BETA_BOUNDS] * n_sk

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        alpha = theta[:n_ks]
        beta = theta[n_ks:]
        log_sd = alpha[ks_idx] + beta[sk_idx]
        log_p, dlogp = log_mass_and_dlogsd(mu, log_sd, L, U)

        nll = -float(np.sum(log_p))
        pen = 0.5 * LAMBDA_BASE * float(np.sum((alpha - PRIOR_LOG_SD) ** 2)) + 0.5 * LAMBDA_SITE * float(np.sum(beta ** 2))

        g_log_sd = -dlogp
        g_alpha = np.bincount(ks_idx, weights=g_log_sd, minlength=n_ks) + LAMBDA_BASE * (alpha - PRIOR_LOG_SD)
        g_beta = np.bincount(sk_idx, weights=g_log_sd, minlength=n_sk) + LAMBDA_SITE * beta
        return nll + pen, np.concatenate([g_alpha, g_beta])

    opt = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500})
    if not opt.success:
        raise RuntimeError(f"Spread optimization did not converge: {opt.message}")

    alpha_hat = opt.x[:n_ks]
    beta_hat = opt.x[n_ks:]
    return {
        "alpha": {f"{k}|slot{s}": float(alpha_hat[i]) for i, (k, s) in enumerate(ks_levels)},
        "beta": {f"{st}|{k}": float(beta_hat[i]) for i, (st, k) in enumerate(sk_levels)},
        "alpha_vec": alpha_hat,
        "beta_vec": beta_hat,
        "ks_map": ks_map,
        "sk_map": sk_map,
        "n_train": int(len(train_df)),
        "n_train_open": int(train_df["is_open_tail"].sum()),
        "n_train_finite": int((~train_df["is_open_tail"]).sum()),
        "fun": float(opt.fun),
        "nit": int(opt.nit),
        "success": bool(opt.success),
    }


def predict_sd(df: pd.DataFrame, fit: dict[str, Any]) -> np.ndarray:
    alpha_vec = fit["alpha_vec"]
    beta_vec = fit["beta_vec"]
    ks_map = fit["ks_map"]
    sk_map = fit["sk_map"]
    a = np.array([alpha_vec[ks_map[(k, int(s))]] for k, s in zip(df["kind"], df["slot"])], dtype=float)
    b = np.array([beta_vec[sk_map[(st, k)]] if (st, k) in sk_map else 0.0 for st, k in zip(df["site"], df["kind"])], dtype=float)
    return np.clip(np.exp(a + b), SD_MIN, SD_MAX)


def validate_bins(scored_bins: pd.DataFrame, methods: list[str]) -> dict[str, float]:
    """Exact lane D bins.validate plus max sum deviation diagnostics."""
    if scored_bins.duplicated(GROUP + ["lo", "hi"]).any():
        raise ValueError("Duplicate bin detected")
    for m in methods:
        vals = scored_bins[m].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals < 0.0).any():
            raise ValueError(f"Invalid probabilities in {m}")
    sums = scored_bins.groupby(GROUP)[methods].sum()
    max_dev = {}
    for m in methods:
        dev = float(np.max(np.abs(sums[m].to_numpy(dtype=float) - 1.0)))
        if dev > 1e-9:
            raise ValueError(f"Incomplete distribution for {m}: max |sum - 1| = {dev}")
        max_dev[m] = dev
    return max_dev


def whole_date_bootstrap(
    df_eval: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Cluster bootstrap resampling entire local calendar dates with replacement.

    Computes paired delta = mean(col_b - col_a). Positive delta means col_a has lower loss.
    """
    dates = sorted(df_eval["local_date"].unique())
    n_dates = len(dates)
    if n_dates == 0:
        return {"n_rows": 0, "n_dates": 0}

    date_to_idx = {d: i for i, d in enumerate(dates)}
    d_idx = df_eval["local_date"].map(date_to_idx).to_numpy(dtype=int)

    # Aggregate sums and counts per calendar date so weighted ratio over resampled dates is exact.
    counts = np.bincount(d_idx, minlength=n_dates).astype(float)
    sum_a = np.bincount(d_idx, weights=df_eval[col_a].to_numpy(dtype=float), minlength=n_dates)
    sum_b = np.bincount(d_idx, weights=df_eval[col_b].to_numpy(dtype=float), minlength=n_dates)

    mean_a = float(sum_a.sum() / counts.sum())
    mean_b = float(sum_b.sum() / counts.sum())
    point_delta = mean_b - mean_a  # positive => col_a (censored) beats col_b (finite_only)

    rng = np.random.default_rng(seed)
    # Sample date indices of shape (n_boot, n_dates)
    draw = rng.integers(0, n_dates, size=(n_boot, n_dates))
    boot_counts = counts[draw].sum(axis=1)
    boot_diff = (sum_b[draw].sum(axis=1) - sum_a[draw].sum(axis=1)) / boot_counts

    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])
    return {
        "n_rows": int(len(df_eval)),
        "n_dates": int(n_dates),
        f"mean_{col_a}": mean_a,
        f"mean_{col_b}": mean_b,
        "paired_diff_b_minus_a": float(point_delta),
        "paired_diff_a_minus_b": float(-point_delta),
        "boot_se": float(np.std(boot_diff, ddof=1)),
        "boot_ci95_b_minus_a": [float(ci_lo), float(ci_hi)],
        "boot_prob_a_better": float(np.mean(boot_diff > 0.0)),
    }


def whole_date_bootstrap_subset(
    all_dates: list[dt.date],
    df_sub: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Whole-date cluster bootstrap over the full September calendar date set (preserving empty-tail days)."""
    n_dates = len(all_dates)
    if len(df_sub) == 0 or n_dates == 0:
        return {"n_rows": 0, "n_dates_total": n_dates, "n_dates_with_rows": 0}

    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    d_idx = df_sub["local_date"].map(date_to_idx).to_numpy(dtype=int)
    counts = np.bincount(d_idx, minlength=n_dates).astype(float)
    sum_a = np.bincount(d_idx, weights=df_sub[col_a].to_numpy(dtype=float), minlength=n_dates)
    sum_b = np.bincount(d_idx, weights=df_sub[col_b].to_numpy(dtype=float), minlength=n_dates)

    mean_a = float(sum_a.sum() / counts.sum())
    mean_b = float(sum_b.sum() / counts.sum())
    point_delta = mean_b - mean_a

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_dates, size=(n_boot, n_dates))
    boot_counts = counts[draw].sum(axis=1)
    valid = boot_counts > 0
    boot_diff = (sum_b[draw[valid]].sum(axis=1) - sum_a[draw[valid]].sum(axis=1)) / boot_counts[valid]

    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])
    return {
        "n_rows": int(len(df_sub)),
        "n_dates_total": int(n_dates),
        "n_dates_with_rows": int(np.sum(counts > 0)),
        "boot_valid_draws": int(np.sum(valid)),
        f"mean_{col_a}": mean_a,
        f"mean_{col_b}": mean_b,
        "paired_diff_b_minus_a": float(point_delta),
        "paired_diff_a_minus_b": float(-point_delta),
        "boot_se": float(np.std(boot_diff, ddof=1)),
        "boot_ci95_b_minus_a": [float(ci_lo), float(ci_hi)],
        "boot_prob_a_better": float(np.mean(boot_diff > 0.0)),
    }


def run_experiment(
    feat: pd.DataFrame,
    cat: pd.DataFrame,
    *,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run the full predeclared censored-vs-finite spread experiment and return structured outputs."""
    panel, cat_clean, m_cols = prepare_panel(feat, cat)

    train_all = panel[panel["ready"] <= FREEZE_DAY].copy()
    train_finite = train_all[~train_all["is_open_tail"]].copy()
    embargo_gap = panel[(panel["ready"] > FREEZE_DAY) & (panel["local_date"] < FREEZE_DATE)].copy()
    test_sep = panel[panel["local_date"] >= FREEZE_DATE].copy()

    # Verify zero leakage boundary.
    assert len(train_all) > 0 and len(train_finite) > 0 and len(test_sep) > 0
    assert int(train_all["ready"].max()) <= FREEZE_DAY
    assert train_all["local_date"].max() < FREEZE_DATE
    assert train_all["available"].max() < test_sep["as_of_utc"].min()

    ks_levels = sorted({(str(k), int(s)) for k, s in zip(train_all["kind"], train_all["slot"])})
    sk_levels = sorted({(str(st), str(k)) for st, k in zip(train_all["site"], train_all["kind"])})

    fit_censored = fit_interval_spread(train_all, ks_levels, sk_levels)
    fit_finite = fit_interval_spread(train_finite, ks_levels, sk_levels)

    test_sep["sd_censored"] = predict_sd(test_sep, fit_censored)
    test_sep["sd_finite_only"] = predict_sd(test_sep, fit_finite)
    test_sep["sd_d_bias_ref"] = test_sep["d_bias_sd"].to_numpy(dtype=float)

    # Integrate over ALL bins of ALL matched September event-slots.
    cat_sep = cat_clean[cat_clean["local_date"] >= FREEZE_DATE].copy()
    scored = cat_sep.merge(
        test_sep[GROUP + ["site", "as_of_utc", "bias_mu", "sd_censored", "sd_finite_only", "sd_d_bias_ref", "is_open_tail"]],
        on=KEY + ["site"],
        how="inner",
    )
    tenths = scored["rule_family"].isin(["routine_metar", "hko"]).to_numpy(dtype=bool)
    bounds = (scored["lo"].to_numpy(), scored["hi"].to_numpy(), scored["unit"].to_numpy(), tenths)
    scored["censored"] = mass(scored["bias_mu"].to_numpy(), scored["sd_censored"].to_numpy(), *bounds)
    scored["finite_only"] = mass(scored["bias_mu"].to_numpy(), scored["sd_finite_only"].to_numpy(), *bounds)
    scored["d_bias_ref"] = mass(scored["bias_mu"].to_numpy(), scored["sd_d_bias_ref"].to_numpy(), *bounds)

    methods = ["censored", "finite_only", "d_bias_ref"]
    max_sum_dev = validate_bins(scored, methods)

    # Multiclass log loss (-log p_winner) and Brier score per event-slot.
    win_rows = scored[scored["winner"] == True].copy()
    for m in methods:
        win_rows[f"ll_{m}"] = -np.log(np.clip(win_rows[m].to_numpy(dtype=float), 1e-15, 1.0))

    sq_df = scored[GROUP].copy()
    for m in methods:
        sq_df[f"brier_{m}"] = (scored[m].to_numpy(dtype=float) - scored["winner"].astype(float).to_numpy()) ** 2
    brier_by_slot = sq_df.groupby(GROUP, as_index=False)[[f"brier_{m}" for m in methods]].sum()
    eval_slots = win_rows[
        GROUP + ["site", "unit", "rule_family", "is_open_tail", "bias_mu", "sd_censored", "sd_finite_only", "sd_d_bias_ref"]
        + [f"ll_{m}" for m in methods]
    ].merge(brier_by_slot, on=GROUP, how="inner", validate="1:1")

    # Event-level (mean across 4 slots) table as well.
    eval_events = eval_slots.groupby(KEY + ["site", "unit", "rule_family", "is_open_tail"], as_index=False)[
        [f"ll_{m}" for m in methods] + [f"brier_{m}" for m in methods] + ["sd_censored", "sd_finite_only", "sd_d_bias_ref"]
    ].mean()

    sep_dates = sorted(eval_slots["local_date"].unique())

    def eval_block(df_in: pd.DataFrame, col_a: str, col_b: str, seed_offset: int) -> dict[str, Any]:
        return {
            "all": whole_date_bootstrap(df_in, col_a, col_b, n_boot=n_boot, seed=seed + seed_offset),
            "open_tail": whole_date_bootstrap_subset(
                sep_dates, df_in[df_in["is_open_tail"]], col_a, col_b, n_boot=n_boot, seed=seed + seed_offset + 1
            ),
            "finite_only": whole_date_bootstrap_subset(
                sep_dates, df_in[~df_in["is_open_tail"]], col_a, col_b, n_boot=n_boot, seed=seed + seed_offset + 2
            ),
        }

    # Breakdowns by kind, slot, and unit (censored vs finite_only, event-slot level).
    breakdowns: dict[str, dict[str, Any]] = {}
    for col_name in ["kind", "slot", "unit"]:
        sub_dict = {}
        for val, grp in eval_slots.groupby(col_name):
            sub_dict[str(val)] = whole_date_bootstrap_subset(
                sep_dates, grp, "ll_censored", "ll_finite_only", n_boot=n_boot, seed=seed + 100
            )
        breakdowns[col_name] = sub_dict

    # Per-city coverage ledger across the full 51-city Jun-Sep catalogue.
    cat_win = cat_clean[cat_clean["winner"] == True].copy()
    cat_win["is_open_tail"] = cat_win["lo"].isna() | cat_win["hi"].isna()
    cat_win["is_sep"] = cat_win["local_date"] >= FREEZE_DATE
    feat_ev = panel.drop_duplicates(KEY)[KEY + ["site", "ready"]].copy()
    cov_m = cat_win.merge(feat_ev, on=KEY + ["site"], how="left", indicator=True)
    cov_m["matched"] = cov_m["_merge"] == "both"
    cov_m["in_train_all"] = cov_m["matched"] & (cov_m["ready"] <= FREEZE_DAY)
    cov_m["in_sep_test"] = cov_m["matched"] & cov_m["is_sep"]

    cov_city = (
        cov_m.groupby(["city", "site", "unit", "rule_family"], as_index=False)
        .agg(
            cat_events=("winner", "size"),
            matched_events=("matched", "sum"),
            missing_events=("matched", lambda s: int((~s).sum())),
            cat_open_total=("is_open_tail", "sum"),
            train_all_events=("in_train_all", "sum"),
            train_open_events=("is_open_tail", lambda s: int((s & cov_m.loc[s.index, "in_train_all"]).sum())),
            sep_cat_events=("is_sep", "sum"),
            sep_matched_events=("in_sep_test", "sum"),
            sep_open_events=("is_open_tail", lambda s: int((s & cov_m.loc[s.index, "in_sep_test"]).sum())),
            date_min=("local_date", "min"),
            date_max=("local_date", "max"),
        )
        .sort_values(["missing_events", "city"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # Per-date paired metrics in September.
    paired_by_date = (
        eval_slots.groupby("local_date", as_index=False)
        .agg(
            n_event_slots=("ll_censored", "size"),
            n_open_slots=("is_open_tail", "sum"),
            ll_censored=("ll_censored", "mean"),
            ll_finite_only=("ll_finite_only", "mean"),
            ll_d_bias_ref=("ll_d_bias_ref", "mean"),
            sd_censored=("sd_censored", "mean"),
            sd_finite_only=("sd_finite_only", "mean"),
        )
        .sort_values("local_date")
        .reset_index(drop=True)
    )
    paired_by_date["diff_finite_minus_censored"] = paired_by_date["ll_finite_only"] - paired_by_date["ll_censored"]

    # Spread parameter summary comparing censored vs finite_only.
    sd_ratio = test_sep["sd_censored"].to_numpy() / test_sep["sd_finite_only"].to_numpy()
    sd_summary = {
        "sep_mean_sd_censored": float(test_sep["sd_censored"].mean()),
        "sep_mean_sd_finite_only": float(test_sep["sd_finite_only"].mean()),
        "sep_mean_sd_d_bias_ref": float(test_sep["sd_d_bias_ref"].mean()),
        "sep_median_ratio_censored_over_finite": float(np.median(sd_ratio)),
        "sep_mean_ratio_censored_over_finite": float(np.mean(sd_ratio)),
        "sep_frac_sd_censored_gt_finite": float(np.mean(sd_ratio > 1.0)),
        "alpha_sd_censored": {k: float(math.exp(v)) for k, v in fit_censored["alpha"].items()},
        "alpha_sd_finite_only": {k: float(math.exp(v)) for k, v in fit_finite["alpha"].items()},
    }

    summary = {
        "protocol": {
            "job_id": "wx-censored-20261230",
            "date_window": {"start": str(START), "freeze_date": str(FREEZE_DATE), "dev_end": str(DEV_END), "freeze_day": FREEZE_DAY},
            "prior_log_sd": PRIOR_LOG_SD,
            "lambda_base": LAMBDA_BASE,
            "lambda_site": LAMBDA_SITE,
            "sd_bounds": [SD_MIN, SD_MAX],
            "bootstrap_iters": n_boot,
            "bootstrap_seed": seed,
            "m_model_cols_count": len(m_cols),
        },
        "cohorts": {
            "catalogue_events_total": int(len(cat_win)),
            "catalogue_cities_total": int(cat_win["city"].nunique()),
            "catalogue_open_tail_total": int(cat_win["is_open_tail"].sum()),
            "matched_events_total": int(panel.drop_duplicates(KEY).shape[0]),
            "matched_event_slots_total": int(len(panel)),
            "matched_cities_total": int(panel["city"].nunique()),
            "missing_cities": sorted(set(cat_win["city"]) - set(panel["city"])),
            "missing_events_total": int((~cov_m["matched"]).sum()),
            "train_all_events": int(train_all.drop_duplicates(KEY).shape[0]),
            "train_all_slots": int(len(train_all)),
            "train_all_open_events": int(train_all.drop_duplicates(KEY)["is_open_tail"].sum()),
            "train_all_open_slots": int(train_all["is_open_tail"].sum()),
            "train_finite_events": int(train_finite.drop_duplicates(KEY).shape[0]),
            "train_finite_slots": int(len(train_finite)),
            "embargo_gap_events": int(embargo_gap.drop_duplicates(KEY).shape[0]),
            "embargo_gap_slots": int(len(embargo_gap)),
            "embargo_gap_open_events": int(embargo_gap.drop_duplicates(KEY)["is_open_tail"].sum()),
            "test_sep_events": int(test_sep.drop_duplicates(KEY).shape[0]),
            "test_sep_slots": int(len(test_sep)),
            "test_sep_dates": int(test_sep["local_date"].nunique()),
            "test_sep_open_events": int(test_sep.drop_duplicates(KEY)["is_open_tail"].sum()),
            "test_sep_open_slots": int(test_sep["is_open_tail"].sum()),
            "test_sep_finite_events": int((~test_sep.drop_duplicates(KEY)["is_open_tail"]).sum()),
            "test_sep_finite_slots": int((~test_sep["is_open_tail"]).sum()),
        },
        "embargo_checks": {
            "train_max_ready": int(train_all["ready"].max()),
            "train_max_local_date": str(train_all["local_date"].max()),
            "train_max_available_utc": str(train_all["available"].max()),
            "test_sep_min_local_date": str(test_sep["local_date"].min()),
            "test_sep_max_local_date": str(test_sep["local_date"].max()),
            "test_sep_min_as_of_utc": str(test_sep["as_of_utc"].min()),
            "strict_available_before_as_of": bool(train_all["available"].max() < test_sep["as_of_utc"].min()),
        },
        "probability_validation": {
            "n_sep_bin_rows": int(len(scored)),
            "n_sep_groups": int(scored.groupby(GROUP).ngroups),
            "max_abs_sum_minus_1": max_sum_dev,
        },
        "fit_diagnostics": {
            "censored": {k: v for k, v in fit_censored.items() if k not in ("alpha_vec", "beta_vec", "ks_map", "sk_map")},
            "finite_only": {k: v for k, v in fit_finite.items() if k not in ("alpha_vec", "beta_vec", "ks_map", "sk_map")},
            "sd_summary": sd_summary,
        },
        "september_log_loss_event_slots": {
            "censored_vs_finite_only": eval_block(eval_slots, "ll_censored", "ll_finite_only", 10),
            "censored_vs_d_bias_ref": eval_block(eval_slots, "ll_censored", "ll_d_bias_ref", 20),
            "finite_only_vs_d_bias_ref": eval_block(eval_slots, "ll_finite_only", "ll_d_bias_ref", 30),
        },
        "september_log_loss_event_avg": {
            "censored_vs_finite_only": eval_block(eval_events, "ll_censored", "ll_finite_only", 40),
            "censored_vs_d_bias_ref": eval_block(eval_events, "ll_censored", "ll_d_bias_ref", 50),
        },
        "september_brier_event_slots": {
            "censored_vs_finite_only": eval_block(eval_slots, "brier_censored", "brier_finite_only", 60),
        },
        "breakdowns_censored_vs_finite_only": breakdowns,
    }
    return {
        "summary": summary,
        "coverage_by_city": cov_city,
        "paired_by_date": paired_by_date,
        "scored_bins": scored,
        "fit_censored": fit_censored,
        "fit_finite": fit_finite,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default="snapshot")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_ITERS)
    args = ap.parse_args()

    snap_dir = Path(args.snapshot_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feat = pd.read_parquet(snap_dir / "features_jun_sep.parquet")
    cat = pd.read_parquet(snap_dir / "catalogue_bins_jun_sep.parquet")

    res = run_experiment(feat, cat, n_boot=args.n_boot)
    (out_dir / "results.json").write_text(json.dumps(res["summary"], indent=2), encoding="utf-8")
    res["coverage_by_city"].to_csv(out_dir / "coverage_by_city.csv", index=False)
    res["paired_by_date"].to_csv(out_dir / "paired_by_date.csv", index=False)
    print(json.dumps({
        "cohorts": res["summary"]["cohorts"],
        "embargo_checks": res["summary"]["embargo_checks"],
        "probability_validation": res["summary"]["probability_validation"],
        "sd_summary": res["summary"]["fit_diagnostics"]["sd_summary"],
        "september_log_loss_event_slots": res["summary"]["september_log_loss_event_slots"]["censored_vs_finite_only"],
        "september_log_loss_event_slots_vs_d_ref": res["summary"]["september_log_loss_event_slots"]["censored_vs_d_bias_ref"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
