"""Integration tests of the shared pipeline on a cached slice of real one-minute bars."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.topology import FEATURE_NAMES, compute_tda_features
from src.volatility import (complete_minute_grid, minute_controls, repair_wicks,
                            resample_bars, target_and_lags)

pytestmark = pytest.mark.market_data

SLICE_START, SLICE_END = "2022-01-01", "2022-01-31"


@pytest.fixture(scope="module")
def slice_dataset(market_slice: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minute grid and five-minute dataset (target, lags, controls, TDA) of the slice."""
    repaired, _ = repair_wicks(market_slice)
    minute = complete_minute_grid(repaired, SLICE_START, SLICE_END)
    bars5 = resample_bars(minute)
    df = target_and_lags(bars5).join(minute_controls(minute, bars5.index))
    positions = minute.index.get_indexer(df.index)
    tda = compute_tda_features(np.log(minute["close"].to_numpy()), positions, n_jobs=1)
    return minute, df.join(pd.DataFrame(tda, index=df.index, columns=FEATURE_NAMES))


def test_loaded_bars_are_valid_ohlc(market_slice: pd.DataFrame) -> None:
    b = market_slice
    assert len(b) > 30 * 1440 * 0.9
    assert b.index.is_monotonic_increasing and b.index.tz is not None
    assert (b[["open", "high", "low", "close"]] > 0).all().all()
    assert (b["high"] >= b[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (b["low"] <= b[["open", "close"]].min(axis=1) + 1e-9).all()


def test_target_is_forward_and_floored(slice_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, df = slice_dataset
    assert (df["rv_target"].dropna() >= config.VARIANCE_FLOOR).all()
    # The last 5 grid points have an incomplete 30-minute forward window.
    assert df["y"].iloc[-(config.TARGET_BARS - 1):].isna().all()
    assert df["y"].iloc[:-config.TARGET_BARS].notna().all()


def test_features_do_not_use_future_bars(market_slice: pd.DataFrame,
                                         slice_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Perturbing bars at and after t must leave the features at t unchanged."""
    minute, df = slice_dataset
    t = df.index[2000]
    future = minute.copy()
    future.loc[future.index >= t, ["open", "high", "low", "close"]] *= 1.5
    pos = minute.index.get_indexer([t])
    a = compute_tda_features(np.log(minute["close"].to_numpy()), pos, n_jobs=1, warmup=0)
    b = compute_tda_features(np.log(future["close"].to_numpy()), pos, n_jobs=1, warmup=0)
    np.testing.assert_allclose(a[:, 3:], b[:, 3:])  # non-distance features of window (t-60, t]
    ca = minute_controls(minute, pd.DatetimeIndex([t]))
    cb = minute_controls(future, pd.DatetimeIndex([t]))
    pd.testing.assert_frame_equal(ca, cb)


def test_topological_change_comoves_with_forward_volatility(
        slice_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Sec. 9.1: W2(D1(t), D1(t-1)) is positively correlated with forward log-RV."""
    _, df = slice_dataset
    sub = df[["w2_d1", "y", "totpers_d0", "rv1_60"]].dropna()
    assert sub["w2_d1"].corr(sub["y"]) > 0.3
    assert sub["totpers_d0"].corr(sub["rv1_60"]) > 0.5  # frequency confound (Sec. 8.5)
