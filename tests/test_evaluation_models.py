"""Unit tests of losses, the HLN-corrected DM test, economic metrics and the walk-forward."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluation import (annualized_stats, certainty_equivalent, dm_test, model_losses, mse_log,
                            non_overlapping, pct_reduction, qlike, var_violation_rate, vol_target_returns)
from src.models import (ALL_FEATURES, MODEL_SPECS, fit_predict, purged_train_mask, walk_forward,
                        walk_forward_folds)


def test_qlike_and_mse_log_properties() -> None:
    rv = np.array([1.0, 2.0, 0.5])
    assert np.allclose(qlike(rv, rv), 0.0)
    assert (qlike(rv, rv * 1.3) > 0).all() and (qlike(rv, rv / 1.3) > 0).all()
    # QLIKE is asymmetric: under-prediction by a factor is penalised more than over-prediction
    assert qlike(1.0, 0.5) > qlike(1.0, 2.0)
    assert mse_log(1.0, 0.5) == pytest.approx(mse_log(1.0, 2.0))


def test_dm_test_sign_and_null() -> None:
    rng = np.random.default_rng(0)
    base = rng.exponential(1.0, 5000)
    better = base - 0.1 + rng.normal(0, 0.05, 5000)
    stat, p = dm_test(base, better)
    assert stat > 5 and p < 1e-6
    stat0, p0 = dm_test(base, base + rng.normal(0, 0.05, 5000))
    assert abs(stat0) < 4 and p0 > 1e-4
    with pytest.raises(ValueError):
        dm_test(base[:5], base[:5])


def test_dm_hln_correction_matches_formula() -> None:
    rng = np.random.default_rng(1)
    d = rng.normal(0.1, 1.0, 400)
    stat, _ = dm_test(d, np.zeros_like(d), h=6)
    n, h = 400, 6
    u = d - d.mean()
    lrv = u @ u / n + sum(2 * (1 - k / h) * (u[k:] @ u[:-k]) / n for k in range(1, h))
    dm = d.mean() / np.sqrt(lrv / n)
    assert stat == pytest.approx(np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) * dm)


def test_economic_metrics() -> None:
    assert pct_reduction(1.0, 0.9) == pytest.approx(10.0)
    rng = np.random.default_rng(2)
    sigma = 0.01
    ret = rng.normal(0, sigma, 200_000)
    var = np.full_like(ret, sigma ** 2)
    assert var_violation_rate(ret, var, 0.05) == pytest.approx(0.05, abs=0.003)
    R = vol_target_returns(ret, var)
    st = annualized_stats(R)
    assert st["vol"] == pytest.approx(config.VOL_TARGET_ANNUAL, rel=0.01)
    # leverage cap binds when forecast volatility is tiny
    R_cap = vol_target_returns(np.ones(3), np.full(3, 1e-12))
    assert np.allclose(R_cap, config.LEVERAGE_CAP)
    assert certainty_equivalent(0.1, 0.04, 2) == pytest.approx(0.06)
    idx = pd.date_range("2022-01-01", periods=12, freq="5min", tz="UTC")
    assert len(non_overlapping(pd.DataFrame({"a": range(12)}, index=idx))) == 2


def test_folds_and_purging() -> None:
    idx = pd.date_range("2021-12-01", "2022-03-15", freq="5min", tz="UTC")
    folds = walk_forward_folds(idx)
    assert folds[0][0] == pd.Timestamp("2022-01-01", tz="UTC")
    assert all((e - s) == pd.Timedelta(days=30) for s, e in folds)
    mask = purged_train_mask(idx, folds[0][0])
    last_train = idx[mask][-1]
    # last training label window (t, t+30min] ends exactly at the test start
    assert last_train == pd.Timestamp("2021-12-31 23:30", tz="UTC")


def test_walk_forward_on_synthetic_panel() -> None:
    rng = np.random.default_rng(4)
    idx = pd.date_range("2021-11-01", "2022-02-15", freq="5min", tz="UTC")
    df = pd.DataFrame(rng.normal(size=(len(idx), len(ALL_FEATURES))), index=idx, columns=ALL_FEATURES)
    df["y"] = -10 + 0.5 * df["har_m"] + 0.3 * df["w2_d1"] + rng.normal(0, 0.2, len(idx))
    df["rv_target"] = np.exp(df["y"])
    df["ret30"] = rng.normal(0, 0.01, len(idx))
    fc = walk_forward(df, ["HAR-RV", "HAR+TDA"])
    assert fc.index.min() >= pd.Timestamp("2022-01-01", tz="UTC")
    q, _ = model_losses(fc, ["HAR-RV", "HAR+TDA"])
    assert q["HAR+TDA"].mean() < q["HAR-RV"].mean()  # informative feature lowers QLIKE
    with pytest.raises(ValueError):
        walk_forward(df, ["nope"])


def test_model_specs_feature_counts() -> None:
    assert len(MODEL_SPECS["XGBoost+RVrob+TDA"][1]) == 21
    assert len(MODEL_SPECS["HAR+RVrob+TDA"][1]) == 13
    assert len(MODEL_SPECS["XGBoost+RVrob+TDA (no flag)"][1]) == 20
    assert "degenerate" not in MODEL_SPECS["XGBoost+RVrob+TDA (no flag)"][1]
    pred = fit_predict("har", np.c_[np.arange(10.0)], np.arange(10.0) * 2 + 1, np.array([[20.0]]))
    assert pred[0] == pytest.approx(41.0)
