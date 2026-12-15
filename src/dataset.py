"""Aligned five-minute forecasting dataset (target, HAR lags, controls, TDA features)."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from data.data_loader import load_minute_bars
from src import config
from src.topology import FEATURE_NAMES, compute_tda_features
from src.volatility import (complete_minute_grid, minute_controls, repair_wicks, thin_minutes,
                            resample_bars, target_and_lags)

log = logging.getLogger(__name__)

HAR_COLS = ["har_s", "har_m", "har_l"]
RV1_COLS = ["rv1_15", "rv1_60"]
RVROB_COLS = ["rv1_15", "rv1_60", "bv_15", "bv_60", "rr_15", "rr_60"]
CACHE_VERSION = "v1"


def ticker_of(asset: str) -> str:
    """Massive ticker of an asset label ('BTC' or 'ETH')."""
    tickers = {"BTC": config.TICKER_BTC, "ETH": config.TICKER_ETH}
    if asset not in tickers:
        raise ValueError(f"unknown asset {asset!r}")
    return tickers[asset]


def build_dataset(asset: str, start: str = config.SAMPLE_START, end: str = config.SAMPLE_END,
                  use_cache: bool = True, no_trade_share: float = 0.0) -> tuple[pd.DataFrame, dict]:
    """Five-minute dataset for ``asset`` over ``[start, end]``.

    Returns a frame indexed by the UTC grid time t with columns ``y`` (log
    target), ``rv_target``, ``ret30``, HAR lags ``HAR_COLS``, controls
    ``RVROB_COLS``, ``flat_share_60``, ``volume5`` (volume of the five-minute bar
    stamped t-5) and the twelve TDA features, plus a metadata dict.
    ``no_trade_share > 0`` flattens that share of each day's lowest-volume
    minutes before cleaning (``thin_minutes``; sensitivity check only). Rows whose
    target or HAR lags are missing are kept (NaN); models drop them.
    """
    thin_tag = f"_thin{no_trade_share:g}" if no_trade_share > 0 else ""
    path = config.FEATURE_CACHE_DIR / f"{asset}_{start}_{end}{thin_tag}_{CACHE_VERSION}.pkl"
    meta_path = path.with_suffix(".json")
    if use_cache and path.exists() and meta_path.exists():
        return pd.read_pickle(path), json.loads(meta_path.read_text())
    bars, load_meta = load_minute_bars(ticker_of(asset), start, end)
    bars = thin_minutes(bars, no_trade_share)
    repaired, n_repaired = repair_wicks(bars)
    minute = complete_minute_grid(repaired, start, end)
    bars5 = resample_bars(minute)
    df = target_and_lags(bars5)
    df = df.join(minute_controls(minute, df.index))
    df["volume5"] = bars5["volume"].shift(1)
    positions = minute.index.get_indexer(df.index)
    assert (positions >= 0).all(), "grid times must lie on the minute grid"
    t0 = time.time()
    tda = compute_tda_features(np.log(minute["close"].to_numpy()), positions)
    log.info("%s: TDA features for %d windows in %.0fs", asset, len(positions), time.time() - t0)
    df = df.join(pd.DataFrame(tda, index=df.index, columns=FEATURE_NAMES))
    meta = {
        "asset": asset, "ticker": ticker_of(asset), "start": start, "end": end,
        "minute_bars": int(len(bars)), "minute_grid": int(len(minute)),
        "missing_minutes": int(minute["close"].isna().sum()),
        "wick_repairs": n_repaired,
        "flat_minute_share": float(((minute["open"] == minute["high"]) & (minute["high"] == minute["low"])
                                    & (minute["low"] == minute["close"]))[minute["close"].notna()].mean()),
        "grid_rows": int(len(df)), "first": str(df.index[0]), "last": str(df.index[-1]),
        "degenerate_share": float(df["degenerate"].mean()),
        "data_sources": load_meta["data_sources"], "warnings": load_meta["warnings"],
    }
    log.info("%s dataset: %s", asset, {k: v for k, v in meta.items() if k != "warnings"})
    config.FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    meta_path.write_text(json.dumps(meta, indent=2))
    return df, meta


def daily_volume(asset: str, start: str = config.SAMPLE_START, end: str = config.SAMPLE_END) -> pd.Series:
    """Daily (UTC) traded volume of ``asset`` from the one-minute bars (liquidity diagnostic, Sec. 9.4)."""
    bars, _ = load_minute_bars(ticker_of(asset), start, end)
    return bars["volume"].resample("1D").sum()
