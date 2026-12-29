"""Automated verification suite for wx-censored-20261230 (runs on Colab CPU via pytest)."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import wx_censored_experiment as exp

SNAP_DIR = Path(os.environ.get("WX_SNAPSHOT_DIR", "snapshot"))


@pytest.fixture(scope="module")
def snapshot_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    feat = pd.read_parquet(SNAP_DIR / "features_jun_sep.parquet")
    cat = pd.read_parquet(SNAP_DIR / "catalogue_bins_jun_sep.parquet")
    return feat, cat


@pytest.fixture(scope="module")
def baseline_run(snapshot_frames: tuple[pd.DataFrame, pd.DataFrame]) -> dict:
    feat, cat = snapshot_frames
    return exp.run_experiment(feat, cat, n_boot=500, seed=20260930)


def test_date_seal_no_post_september(snapshot_frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    feat, cat = snapshot_frames
    for name, df in [("features", feat), ("catalogue", cat)]:
        ld = pd.to_datetime(df["local_date"]).dt.date
        assert ld.min() >= dt.date(2026, 6, 1), f"{name} below 2026-06-01"
        assert ld.max() <= dt.date(2026, 9, 30), f"{name} above 2026-09-30"
        assert int((ld > dt.date(2026, 9, 30)).sum()) == 0
    forbidden = {"slug", "event_id", "yes_token", "no_token", "condition_id", "event_volume", "volume", "fee_rate"}
    assert forbidden.isdisjoint(set(cat.columns))
    assert forbidden.isdisjoint(set(feat.columns))


def test_log_mass_and_analytical_gradient() -> None:
    rng = np.random.default_rng(42)
    mu = np.array([20.0, 20.0, 20.0, 10.0, 30.0, 15.0, 25.0])
    log_sd = np.log(np.array([1.5, 2.0, 1.2, 0.9, 1.1, 2.5, 0.8]))
    lo = np.array([19.0, np.nan, 26.0, 68.0, np.nan, 75.0, 25.0])
    hi = np.array([21.0, 15.0, np.nan, 70.0, 80.0, np.nan, 25.0])
    unit = np.array(["C", "C", "C", "F", "F", "F", "C"])
    tenths = np.array([False, True, False, False, True, False, True])

    L, U = exp.bin_thresholds_c(lo, hi, unit, tenths)
    log_p, dlogp = exp.log_mass_and_dlogsd(mu, log_sd, L, U)
    p_ref = exp.mass(mu, np.exp(log_sd), lo, hi, unit, tenths)
    np.testing.assert_allclose(np.exp(log_p), p_ref, rtol=1e-10, atol=1e-12)

    eps = 1e-6
    lp_plus, _ = exp.log_mass_and_dlogsd(mu, log_sd + eps, L, U)
    lp_minus, _ = exp.log_mass_and_dlogsd(mu, log_sd - eps, L, U)
    fd = (lp_plus - lp_minus) / (2.0 * eps)
    np.testing.assert_allclose(dlogp, fd, rtol=1e-5, atol=1e-6)


def test_embargo_and_station_unit_rules(snapshot_frames: tuple[pd.DataFrame, pd.DataFrame], baseline_run: dict) -> None:
    feat, cat = snapshot_frames
    chk = baseline_run["summary"]["embargo_checks"]
    assert chk["train_max_ready"] <= exp.FREEZE_DAY
    assert chk["train_max_local_date"] <= "2026-08-28"
    assert chk["strict_available_before_as_of"] is True
    assert chk["test_sep_min_local_date"] == "2026-09-01"
    assert chk["test_sep_max_local_date"] <= "2026-09-30"

    assert sorted(cat.loc[cat["city"] == "denver", "site"].unique().tolist()) == ["KBKF"]
    assert sorted(cat.loc[cat["city"] == "hong-kong", "site"].unique().tolist()) == ["HKO"]
    assert set(cat["unit"].unique()) == {"C", "F"}


def test_probability_sums_and_validity(baseline_run: dict) -> None:
    scored = baseline_run["scored_bins"]
    max_dev = exp.validate_bins(scored, ["censored", "finite_only", "d_bias_ref"])
    for m, dev in max_dev.items():
        assert dev <= 1e-9, f"{m} sum deviation {dev} > 1e-9"


def test_future_label_invariance(snapshot_frames: tuple[pd.DataFrame, pd.DataFrame], baseline_run: dict) -> None:
    """Mutate ALL September winner labels and release timestamps; verify ZERO change in fit or predictions."""
    feat, cat = snapshot_frames
    cat_mut = cat.copy()
    sep_mask = pd.to_datetime(cat_mut["local_date"]).dt.date >= exp.FREEZE_DATE

    # Flip every September winner to a DIFFERENT bin within each event (cyclically shift by +1).
    sep_df = cat_mut.loc[sep_mask].copy()
    new_win = sep_df.groupby(exp.KEY)["winner"].transform(lambda s: np.roll(s.to_numpy(), 1))
    assert int((new_win.to_numpy() != sep_df["winner"].to_numpy()).sum()) > 0
    cat_mut.loc[sep_mask, "winner"] = new_win.to_numpy()
    # Also perturb September close_utc and available by -10 days to prove embargo blocks future labels.
    cat_mut.loc[sep_mask, "close_utc"] = pd.to_datetime(cat_mut.loc[sep_mask, "close_utc"], utc=True) - pd.Timedelta(days=10)
    cat_mut.loc[sep_mask, "available"] = pd.to_datetime(cat_mut.loc[sep_mask, "available"], utc=True) - pd.Timedelta(days=10)

    mut_run = exp.run_experiment(feat, cat_mut, n_boot=100, seed=20260930)

    # 1. Exact bitwise/numerical invariance of fitted parameters.
    np.testing.assert_array_equal(baseline_run["fit_censored"]["alpha_vec"], mut_run["fit_censored"]["alpha_vec"])
    np.testing.assert_array_equal(baseline_run["fit_censored"]["beta_vec"], mut_run["fit_censored"]["beta_vec"])
    np.testing.assert_array_equal(baseline_run["fit_finite"]["alpha_vec"], mut_run["fit_finite"]["alpha_vec"])
    np.testing.assert_array_equal(baseline_run["fit_finite"]["beta_vec"], mut_run["fit_finite"]["beta_vec"])

    # 2. Exact invariance of all September predicted bin probabilities across all 3 models.
    b_bins = baseline_run["scored_bins"].sort_values(exp.GROUP + ["lo", "hi"], na_position="first").reset_index(drop=True)
    m_bins = mut_run["scored_bins"].sort_values(exp.GROUP + ["lo", "hi"], na_position="first").reset_index(drop=True)
    for col in ["censored", "finite_only", "d_bias_ref"]:
        max_diff = float(np.max(np.abs(b_bins[col].to_numpy() - m_bins[col].to_numpy())))
        assert max_diff == 0.0, f"Future-label leak in {col}: max_diff={max_diff}"
