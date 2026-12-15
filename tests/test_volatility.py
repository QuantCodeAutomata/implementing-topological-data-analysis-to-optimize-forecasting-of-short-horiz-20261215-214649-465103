"""Unit tests of bar cleaning, the Yang-Zhang target, HAR lags and one-minute controls."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.volatility import (complete_minute_grid, minute_controls, repair_wicks, resample_bars, thin_minutes,
                            rogers_satchell, target_and_lags, yz_rolling, yz_weight)


def test_repair_wicks_clips_only_extreme_wicks() -> None:
    bars = pd.DataFrame({"open": [100.0, 100.0], "high": [130.0, 110.0],
                         "low": [60.0, 95.0], "close": [101.0, 101.0]})
    out, n = repair_wicks(bars)
    assert n == 1
    assert out.loc[0, "high"] == 101.0 and out.loc[0, "low"] == 100.0
    assert out.loc[1, "high"] == 110.0 and out.loc[1, "low"] == 95.0


def test_repair_wicks_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError):
        repair_wicks(pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0]}), threshold=1.5)


def test_rogers_satchell_nonnegative_and_zero_for_flat_bar() -> None:
    bars = pd.DataFrame({"open": [100.0, 100.0], "high": [100.0, 103.0], "low": [100.0, 98.0], "close": [100.0, 101.0]})
    rs = rogers_satchell(bars)
    assert rs.iloc[0] == 0.0
    assert rs.iloc[1] > 0.0


def test_yz_weight_formula() -> None:
    assert yz_weight(6) == pytest.approx(0.34 / (1.34 + 7 / 5))
    assert yz_weight(1) == 0.0
    assert 0.0 < yz_weight(96) < yz_weight(6) + 1.0


def test_yz_rolling_matches_manual_formula(synthetic_minutes: pd.DataFrame) -> None:
    bars5 = resample_bars(synthetic_minutes)
    n = 6
    got = yz_rolling(bars5, n).iloc[n - 1]
    sub = bars5.iloc[:n]
    oc = np.log(sub["close"] / sub["open"])
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    expected = k * oc.var(ddof=1) + (1 - k) * rogers_satchell(sub).mean()
    assert got == pytest.approx(expected)


def test_target_is_forward_and_lags_backward(synthetic_minutes: pd.DataFrame) -> None:
    bars5 = resample_bars(synthetic_minutes)
    df = target_and_lags(bars5)
    t = 200
    fwd = yz_rolling(bars5.iloc[t:t + 6], 6).iloc[-1]
    assert df["rv_target"].iloc[t] == pytest.approx(max(fwd, config.VARIANCE_FLOOR))
    assert df["y"].iloc[t] == pytest.approx(np.log(df["rv_target"].iloc[t]))
    back = yz_rolling(bars5.iloc[t - 12:t], 12).iloc[-1]
    assert df["har_m"].iloc[t] == pytest.approx(np.log(back))
    # no look-ahead: changing bars at or after t leaves the HAR lags at t unchanged
    shocked = bars5.copy()
    shocked.iloc[t:, :4] *= 1.5
    assert target_and_lags(shocked)[["har_s", "har_m", "har_l"]].iloc[t].equals(df[["har_s", "har_m", "har_l"]].iloc[t])
    # ret30 is the close-to-close return from time t to t+30 minutes
    assert df["ret30"].iloc[t] == pytest.approx(np.log(bars5["close"].iloc[t + 5] / bars5["close"].iloc[t - 1]))


def test_variance_floor_applies_to_flat_market() -> None:
    idx = pd.date_range("2021-01-01", periods=200, freq="5min", tz="UTC")
    bars5 = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=idx)
    df = target_and_lags(bars5)
    assert np.allclose(df["y"].dropna(), np.log(config.VARIANCE_FLOOR))


def test_minute_controls_definitions(synthetic_minutes: pd.DataFrame) -> None:
    grid = synthetic_minutes.index[::5][30:40]
    ctl = minute_controls(synthetic_minutes, grid)
    t = grid[0]
    win = synthetic_minutes.loc[t - pd.Timedelta("15min"): t - pd.Timedelta("1min")]
    r = np.log(synthetic_minutes["close"]).diff().loc[win.index]
    assert ctl.loc[t, "rv1_15"] == pytest.approx(np.log((r ** 2).sum()))
    bv = np.pi / 2 * (r.abs() * r.abs().shift(1)).dropna().sum()
    assert ctl.loc[t, "bv_15"] == pytest.approx(np.log(bv))
    rr = ((np.log(win["high"]) - np.log(win["low"])) ** 2).sum() / (4 * np.log(2))
    assert ctl.loc[t, "rr_15"] == pytest.approx(np.log(rr))
    assert (ctl["rv1_60"] > ctl["rv1_15"]).all()


def test_complete_minute_grid_keeps_gaps_missing(synthetic_minutes: pd.DataFrame) -> None:
    gappy = synthetic_minutes.drop(synthetic_minutes.index[10:20])
    full = complete_minute_grid(gappy, "2021-01-01", "2021-01-03")
    assert len(full) == 3 * 1440
    assert full["close"].isna().sum() == 10


def test_thin_minutes_flattens_requested_share(synthetic_minutes: pd.DataFrame) -> None:
    thinned = thin_minutes(synthetic_minutes, 0.4)
    flat = ((thinned["open"] == thinned["high"]) & (thinned["high"] == thinned["low"])
            & (thinned["low"] == thinned["close"]))
    assert abs(flat.mean() - 0.4) < 0.02
    assert (thinned.loc[flat, "volume"] == 0).all()
    prev_close = thinned["close"].shift(1)
    assert np.allclose(thinned.loc[flat, "close"].iloc[1:], prev_close[flat].iloc[1:])
    pd.testing.assert_frame_equal(thin_minutes(synthetic_minutes, 0.0), synthetic_minutes)
    with pytest.raises(ValueError):
        thin_minutes(synthetic_minutes, 1.0)
