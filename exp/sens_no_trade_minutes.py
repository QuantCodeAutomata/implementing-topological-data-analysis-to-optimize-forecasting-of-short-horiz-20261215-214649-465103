"""Sensitivity check: do venue no-trade minutes change the topological forecast gain?

Sec. 8.4 reports that 37% of BTC/USDT and 55% of ETH/USDT one-minute bars on
Binance US are no-trade bars (O = H = L = C). This check rebuilds the
five-minute dataset on a slice of the sample after flattening that share of
each day's lowest-volume minutes (``src.volatility.thin_minutes``), runs the
same walk-forward protocol (Sec. 8.6) and compares the QLIKE gains from adding
the topological features with and without the no-trade minutes.

Run: python -m exp.sens_no_trade_minutes                 (slice, with and without no-trade minutes)
     python -m exp.sens_no_trade_minutes --full-sample   (whole 2020-2023 sample, no-trade minutes
                                                          only; the unchanged case is Experiment 2)
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src import config
from src.dataset import build_dataset
from src.evaluation import dm_test, model_losses, pct_reduction
from src.models import walk_forward

log = logging.getLogger(__name__)

MODELS = ["HAR-RV", "HAR+TDA", "HAR+RVrob", "HAR+RVrob+TDA",
          "XGBoost", "XGBoost+TDA", "XGBoost+RVrob", "XGBoost+RVrob+TDA"]
PAIRS = [("HAR-RV", "HAR+TDA"), ("HAR+RVrob", "HAR+RVrob+TDA"), ("XGBoost", "XGBoost+TDA"),
         ("XGBoost", "XGBoost+RVrob"), ("XGBoost+RVrob", "XGBoost+RVrob+TDA")]
NO_TRADE_SHARE = {"BTC": config.NO_TRADE_SHARE_BTC, "ETH": config.NO_TRADE_SHARE_ETH}


def run_case(asset: str, share: float, start: str, end: str) -> list[dict]:
    """QLIKE levels, reductions and DM statistics of ``PAIRS`` for one asset, no-trade share and sample."""
    df, meta = build_dataset(asset, start, end, no_trade_share=share)
    fc = walk_forward(df, MODELS)
    qlike, _ = model_losses(fc, MODELS)
    mean = qlike.mean()
    rows = []
    for base, alt in PAIRS:
        dm, p = dm_test(qlike[base].to_numpy(), qlike[alt].to_numpy())
        rows.append({
            "asset": asset, "sample": f"{start}..{end}", "no_trade_share_imposed": share,
            "flat_minute_share": round(meta["flat_minute_share"], 4),
            "degenerate_share": round(meta["degenerate_share"], 4), "oos_rows": len(fc),
            "base": base, "alternative": alt, "qlike_base": mean[base], "qlike_alt": mean[alt],
            "qlike_reduction_pct": pct_reduction(mean[base], mean[alt]), "dm": dm, "p_value": p,
        })
    log.info("%s share=%.2f done: %d OOS rows", asset, share, len(fc))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full-sample", action="store_true",
                        help="run the no-trade case over the whole sample instead of the slice")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for asset in config.ASSETS:
        if args.full_sample:
            rows.extend(run_case(asset, NO_TRADE_SHARE[asset], config.SAMPLE_START, config.SAMPLE_END))
            continue
        for share in (0.0, NO_TRADE_SHARE[asset]):
            rows.extend(run_case(asset, share, config.SENS_START, config.SENS_END))
    out = pd.DataFrame(rows)
    name = "sens_no_trade_minutes_full.csv" if args.full_sample else "sens_no_trade_minutes.csv"
    out.to_csv(config.RESULTS_DIR / name, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
