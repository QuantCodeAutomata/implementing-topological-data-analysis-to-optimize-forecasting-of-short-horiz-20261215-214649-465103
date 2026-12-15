"""One-minute crypto OHLCV bars from the QuantX Dataloader REST API.

The paper (Section 8.1) uses one-minute BTC/USDT and ETH/USDT bars from
Binance US, 2020-01-01 to 2023-12-31. Bars are loaded here for the Massive
consolidated USD crypto pairs ``X:BTCUSD`` and ``X:ETHUSD`` (Massive lists no
USDT pairs), one calendar quarter per request, and cached as compressed CSV
files outside the repository so that later runs and tests reuse them.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
RETRY_STATUSES = {429, 500, 502, 503, 504}
CACHE_DIR = Path(os.environ.get("TDA_CACHE_DIR", "/tmp/tda_vol_cache"))

log = logging.getLogger(__name__)


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers(route: str) -> dict[str, str]:
    """Authorization headers; the Massive key is only sent to fetch-ohlcvs."""
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {dataloader_key}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = massive_key
    return headers


def _request(method: str, route: str, body: dict | None = None) -> dict:
    """One Dataloader call with bounded retries on transient statuses."""
    headers = _headers(route)
    response = None
    for attempt in range(4):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        try:
            response = requests.request(
                method, API_ROOT + route, json=body, headers=headers, timeout=900
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == 3:
                raise DataloaderError(f"{route}: transient network error {exc}") from exc
            time.sleep(5 * 2**attempt)
            continue
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    assert response is not None
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": request["tickers"][0].replace(":", "_"),
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy_single(wide: pd.DataFrame, detail: dict) -> pd.DataFrame:
    """Map one-ticker columns (open.. or alias_open..) to a UTC-indexed frame."""
    ticker, alias = detail["ticker"], detail.get("alias") or ""
    columns = {}
    for field in FIELDS:
        for name in (field, f"{alias}_{field}", f"{ticker}_{field}"):
            if name in wide.columns:
                columns[name] = field
                break
        else:
            raise DataloaderError(f"{ticker}: no {field} column in the answer")
    bars = wide[list(columns)].rename(columns=columns).astype(float)
    bars.index = pd.DatetimeIndex(pd.to_datetime(wide["timestamp"], utc=True), name="timestamp")
    return bars.dropna(subset=["close"])


def _quarters(start_date: str, end_date: str) -> list[tuple[str, str]]:
    """Calendar-quarter request windows covering [start_date, end_date]."""
    starts = pd.date_range(pd.Timestamp(start_date).to_period("Q").start_time, end_date, freq="QS")
    out = []
    for s in starts:
        e = min(s + pd.offsets.QuarterEnd(0), pd.Timestamp(end_date))
        out.append((max(s, pd.Timestamp(start_date)).strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
    return out


def _load_window(ticker: str, start: str, end: str, use_cache: bool) -> tuple[pd.DataFrame, dict]:
    """One ticker over one window, cached as compressed CSV outside the repository."""
    request = {
        "tickers": [ticker], "timeframe": "1m", "start_date": start, "end_date": end,
        "source": "massive", "price_decimals": 8,
    }
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, index_col="timestamp")
        bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index, utc=True), name="timestamp")
        return bars, json.loads(meta_path.read_text())
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    if not details or details[0].get("error"):
        raise DataloaderError(f"{ticker} {start}..{end}: {details}")
    bars = _tidy_single(_bars_of(answer, request), details[0])
    if bars.empty:
        raise DataloaderError(f"{ticker} {start}..{end}: empty result")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path)
    meta_path.write_text(json.dumps(details[0], default=str))
    return bars, details[0]


def load_minute_bars(
    ticker: str, start_date: str, end_date: str, use_cache: bool = True
) -> tuple[pd.DataFrame, dict]:
    """One-minute OHLCV bars of ``ticker`` over the inclusive window.

    Returns a frame indexed by UTC minute timestamps with float columns
    open, high, low, close, volume (sorted, duplicates dropped; absent minutes
    are not filled), and metadata with the ``ticker_details`` of every request,
    the ``data_source`` values, and all warnings.
    """
    if pd.Timestamp(end_date) < pd.Timestamp(start_date):
        raise ValueError("end_date precedes start_date")
    frames, details = [], []
    for start, end in _quarters(start_date, end_date):
        t0 = time.time()
        bars, detail = _load_window(ticker, start, end, use_cache)
        log.info("%s %s..%s: %d bars in %.1fs", ticker, start, end, len(bars), time.time() - t0)
        frames.append(bars)
        details.append(detail)
    bars = pd.concat(frames).sort_index()
    bars = bars[~bars.index.duplicated(keep="first")]
    _validate(bars, ticker)
    meta = {
        "ticker": ticker,
        "rows": int(len(bars)),
        "first": str(bars.index[0]),
        "last": str(bars.index[-1]),
        "data_sources": sorted({str(d.get("data_source")) for d in details}),
        "warnings": sorted({w for d in details for w in (d.get("warnings") or [])}),
        "ticker_details": details,
    }
    return bars, meta


def _validate(bars: pd.DataFrame, ticker: str) -> None:
    """Basic sanity checks on loaded bars; raises on schema or value errors."""
    if bars.empty:
        raise DataloaderError(f"{ticker}: no bars")
    if not bars.index.is_monotonic_increasing:
        raise DataloaderError(f"{ticker}: unsorted index")
    if (bars[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataloaderError(f"{ticker}: non-positive prices")
    if (bars["volume"] < 0).any():
        raise DataloaderError(f"{ticker}: negative volume")
