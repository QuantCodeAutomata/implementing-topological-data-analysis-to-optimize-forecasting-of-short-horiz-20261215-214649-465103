"""Bar cleaning, the Yang-Zhang-type target, HAR lags and one-minute controls.

Time convention: the five-minute grid time ``t`` is a five-minute boundary.
A bar stamped ``s`` covers ``[s, s+bar)``. Information available at ``t`` is
every bar stamped before ``t``; the forward target at ``t`` uses the six
five-minute bars stamped ``t, t+5, ..., t+25`` (the interval ``(t, t+30min]``
in the paper's notation, Sec. 8.2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

OHLC = ["open", "high", "low", "close"]


def repair_wicks(bars: pd.DataFrame, threshold: float = config.WICK_REPAIR_THRESHOLD) -> tuple[pd.DataFrame, int]:
    """Clip wicks that extend beyond the candle body by more than ``threshold``.

    Sec. 8.1: "repair any wick exceeding the candle body by more than 15%,
    clipping it back to the body". The excess is measured relative to the body
    edge price: a high above ``max(O, C) * (1 + threshold)`` is set to
    ``max(O, C)``, a low below ``min(O, C) * (1 - threshold)`` to ``min(O, C)``.
    Returns the repaired copy and the number of bars altered.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie in (0, 1)")
    out = bars.copy()
    body_hi = out[["open", "close"]].max(axis=1)
    body_lo = out[["open", "close"]].min(axis=1)
    bad_hi = out["high"] > body_hi * (1.0 + threshold)
    bad_lo = out["low"] < body_lo * (1.0 - threshold)
    out.loc[bad_hi, "high"] = body_hi[bad_hi]
    out.loc[bad_lo, "low"] = body_lo[bad_lo]
    return out, int((bad_hi | bad_lo).sum())


def complete_minute_grid(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Reindex one-minute bars to every minute of ``[start, end]`` (UTC); absent minutes stay NaN."""
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta("1D") - pd.Timedelta("1min"),
                        freq="1min", name="timestamp")
    return bars.reindex(idx)


def resample_bars(minute: pd.DataFrame, minutes: int = config.BAR_MINUTES) -> pd.DataFrame:
    """Aggregate one-minute OHLCV bars into left-stamped ``minutes``-minute bars.

    A coarse bar exists when at least one of its minutes has a bar.
    """
    rule = f"{minutes}min"
    g = minute.resample(rule, label="left", closed="left")
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(min_count=1),
    })
    return out


def rogers_satchell(bars: pd.DataFrame) -> pd.Series:
    """RS_j = ln(H/O) ln(H/C) + ln(L/O) ln(L/C) (Sec. 8.2)."""
    o, h, l, c = (np.log(bars[k]) for k in OHLC)
    return (h - o) * (h - c) + (l - o) * (l - c)


def yz_weight(n: int) -> float:
    """k = 0.34 / (1.34 + (n+1)/(n-1)) (Sec. 8.2); k -> 0 as n -> 1."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return 0.0
    return config.YZ_ALPHA / (1.0 + config.YZ_ALPHA + (n + 1) / (n - 1))


def yz_rolling(bars: pd.DataFrame, n: int) -> pd.Series:
    """Yang-Zhang-type variance over the ``n`` bars ending at each bar (inclusive).

    RV_hat_n = k Var(ln(C_j/O_j)) + (1-k) mean(RS_j) (Sec. 8.2), sample variance
    with ddof = 1. For n = 1 the weight k is 0 and RV_hat_1 = RS_j.
    Requires all ``n`` bars to be present.
    """
    rs = rogers_satchell(bars)
    k = yz_weight(n)
    mean_rs = rs.rolling(n, min_periods=n).mean()
    if n == 1:
        return mean_rs
    oc = np.log(bars["close"] / bars["open"])
    var_oc = oc.rolling(n, min_periods=n).var(ddof=1)
    return k * var_oc + (1.0 - k) * mean_rs


def target_and_lags(bars5: pd.DataFrame) -> pd.DataFrame:
    """Forward 30-minute log target and backward HAR log-RV lags on the 5-minute grid.

    Columns: ``rv_target`` (floored RV_hat_6 of bars t..t+25), ``y`` = ln(rv_target),
    ``har_s``, ``har_m``, ``har_l`` = ln(max(RV_hat_n, floor)) over the 1, 12, 96
    bars stamped before t (Sec. 8.2-8.3), and ``ret30`` = ln(C_{t+25}/C_{t-5}),
    the realized close-to-close return over the next 30 minutes (Sec. 9.6).
    """
    n = config.TARGET_BARS
    floor = config.VARIANCE_FLOOR
    out = pd.DataFrame(index=bars5.index)
    fwd = yz_rolling(bars5, n).shift(-(n - 1))  # bars t .. t+5(n-1)
    out["rv_target"] = fwd.clip(lower=floor)
    out["y"] = np.log(out["rv_target"])
    for name, nb in (("har_s", config.HAR_BARS_S), ("har_m", config.HAR_BARS_M), ("har_l", config.HAR_BARS_L)):
        back = yz_rolling(bars5, nb).shift(1)  # bars t-5nb .. t-5
        out[name] = np.log(back.clip(lower=floor))
    out["ret30"] = np.log(bars5["close"].shift(-(n - 1)) / bars5["close"].shift(1))
    return out


def minute_controls(minute: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """One-minute frequency controls over trailing windows (Sec. 8.5), sampled at ``grid``.

    For each W in ``CONTROL_WINDOWS_MIN`` and the one-minute bars stamped in
    ``[t-W, t)``: RV1 = sum r_i^2, BV = (pi/2) sum |r_i||r_{i-1}|,
    RR = 1/(4 ln 2) sum (ln H_i - ln L_i)^2, with r_i the one-minute
    close-to-close log-return. Each enters the models as ln(max(x, floor)).
    Also returns ``flat_share_60``: the share of flat (O=H=L=C) bars among
    present one-minute bars in the trailing 60 minutes (liquidity diagnostic).
    """
    r = np.log(minute["close"]).diff()
    rr = (np.log(minute["high"]) - np.log(minute["low"])) ** 2
    bvp = r.abs() * r.abs().shift(1)
    flat = ((minute["open"] == minute["high"]) & (minute["high"] == minute["low"])
            & (minute["low"] == minute["close"])).astype(float).where(minute["close"].notna())
    out = pd.DataFrame(index=grid)
    floor = config.VARIANCE_FLOOR
    for w in config.CONTROL_WINDOWS_MIN:
        mp = max(1, w // 2)
        rv = (r ** 2).rolling(w, min_periods=mp).sum().shift(1)
        bv = (np.pi / 2.0) * bvp.rolling(w - 1, min_periods=max(1, mp - 1)).sum().shift(1)
        rrw = rr.rolling(w, min_periods=mp).sum().shift(1) / (4.0 * np.log(2.0))
        out[f"rv1_{w}"] = np.log(rv.reindex(grid).clip(lower=floor))
        out[f"bv_{w}"] = np.log(bv.reindex(grid).clip(lower=floor))
        out[f"rr_{w}"] = np.log(rrw.reindex(grid).clip(lower=floor))
    out["flat_share_60"] = flat.rolling(60, min_periods=1).mean().shift(1).reindex(grid)
    return out


def thin_minutes(bars: pd.DataFrame, flat_share: float) -> pd.DataFrame:
    """Turn the lowest-volume minutes of each UTC day into no-trade bars.

    A no-trade bar has O = H = L = C equal to the previous close and zero
    volume (Sec. 8.1). Within each day the ``flat_share`` fraction of minutes
    with the lowest volume is flattened, so the share of flat bars matches a
    venue's no-trade rate (Sec. 8.4 reports 37% for BTC and 55% for ETH).
    Ties in volume are broken by time order.
    """
    if not 0 <= flat_share < 1:
        raise ValueError("flat_share must lie in [0, 1)")
    out = bars.copy()
    if flat_share == 0:
        return out
    rank = out.groupby(out.index.floor("1D"))["volume"].rank(pct=True, method="first")
    flat = rank <= flat_share
    prev_close = out["close"].where(~flat).ffill().shift(1)
    for col in OHLC:
        out.loc[flat, col] = prev_close[flat]
    out.loc[flat, "volume"] = 0.0
    return out.dropna(subset=["close"])
