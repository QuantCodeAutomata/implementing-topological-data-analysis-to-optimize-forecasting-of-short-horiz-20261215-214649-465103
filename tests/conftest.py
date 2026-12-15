"""Shared fixtures: synthetic minute bars for unit tests and a cached market-data slice."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: tests that load market data through data/data_loader.py")


@pytest.fixture
def synthetic_minutes() -> pd.DataFrame:
    """Three days of one-minute OHLCV bars from a random walk with time-varying volatility."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2021-01-01", periods=3 * 1440, freq="1min", tz="UTC", name="timestamp")
    sigma = 0.001 * (1.0 + 0.8 * np.sin(np.arange(len(idx)) / 300.0))
    r = rng.normal(0.0, sigma)
    close = 100.0 * np.exp(np.cumsum(r))
    open_ = np.r_[100.0, close[:-1]]
    hi = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.0003, len(idx))))
    lo = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.0003, len(idx))))
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close,
                         "volume": rng.uniform(1, 10, len(idx))}, index=idx)


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> pd.DataFrame:
    """BTC one-minute bars for January 2022 through the shared loader, cached under pytest's cache dir."""
    load_dotenv()
    if not os.environ.get("DATALOADER_API_KEY") or not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    cache = request.config.cache.mkdir("tda_market_slice")
    path = cache / "btc_2022_01.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from data.data_loader import load_minute_bars
    from src.config import TICKER_BTC
    bars, _ = load_minute_bars(TICKER_BTC, "2022-01-01", "2022-01-31")
    bars.to_pickle(path)
    return bars
