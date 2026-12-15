"""Experiment 5: economic significance - VaR coverage and volatility targeting (Sec. 9.6).

Run: python -m exp.exp5_economic_value
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config
from src.evaluation import (annualized_stats, certainty_equivalent, non_overlapping, var_violation_rate,
                            verdict, vol_target_returns)
from src.pipeline import get_forecasts

log = logging.getLogger(__name__)

BASE, ALT = "XGBoost+RVrob", "XGBoost+RVrob+TDA"
MODELS = [BASE, ALT]

# Sec. 9.6: VaR violation rates (%) and realized annualized volatility (%) of the 40% target strategy
PAPER_VAR = {("BTC", BASE, 0.01): 3.56, ("BTC", BASE, 0.05): 7.37, ("BTC", ALT, 0.01): 3.50, ("BTC", ALT, 0.05): 7.22,
             ("ETH", BASE, 0.01): 6.45, ("ETH", BASE, 0.05): 11.60, ("ETH", ALT, 0.01): 6.11, ("ETH", ALT, 0.05): 11.22}
PAPER_VOL = {("BTC", BASE): 56.8, ("BTC", ALT): 56.1, ("ETH", BASE): 76.0, ("ETH", ALT): 73.4}
PAPER_CE_RANGE = {"BTC": (6.0, 9.0), "ETH": (17.0, 32.0)}  # CE gain range over gamma in {2, 6, 10}, % per year


def evaluate(asset: str) -> tuple[list[dict], list[dict], list[dict]]:
    """VaR violation rates, volatility-targeting statistics and CE gains on non-overlapping 30-minute periods."""
    fc = non_overlapping(get_forecasts(asset, MODELS)).dropna(subset=["ret30"])
    ret = fc["ret30"].to_numpy()
    var_rows, vt_rows, stats_by_model = [], [], {}
    for m in MODELS:
        var_30m = config.VAR_SCALE_TO_30M * np.exp(fc[m].to_numpy())
        for a in config.VAR_LEVELS:
            rate = 100 * var_violation_rate(ret, var_30m, a)
            paper = PAPER_VAR[(asset, m, a)]
            var_rows.append({"asset": asset, "model": m, "alpha": a, "n": len(fc), "violation_rate_pct": round(rate, 2),
                             "paper_pct": paper, "abs_gap_to_nominal": round(abs(rate - 100 * a), 2),
                             "verdict": verdict(rate, paper)})
        st = annualized_stats(vol_target_returns(ret, var_30m))
        stats_by_model[m] = st
        vt_rows.append({"asset": asset, "model": m, "n": len(fc), "realized_vol_pct": round(100 * st["vol"], 2),
                        "annual_mean_pct": round(100 * st["mean"], 2), "paper_realized_vol_pct": PAPER_VOL[(asset, m)],
                        "verdict": verdict(100 * st["vol"], PAPER_VOL[(asset, m)])})
    ce_rows = []
    lo, hi = PAPER_CE_RANGE[asset]
    for g in config.RISK_AVERSION:
        ce = {m: certainty_equivalent(stats_by_model[m]["mean"], stats_by_model[m]["variance"], g) for m in MODELS}
        gain = 100 * (ce[ALT] - ce[BASE])
        ce_rows.append({"asset": asset, "gamma": g, "ce_control_pct": round(100 * ce[BASE], 2),
                        "ce_tda_pct": round(100 * ce[ALT], 2), "ce_gain_pct_per_year": round(gain, 2),
                        "paper_range_low": lo, "paper_range_high": hi,
                        "verdict": "reproduced" if lo <= gain <= hi else verdict(gain, (lo + hi) / 2)})
    return var_rows, vt_rows, ce_rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    tables: dict[str, list[dict]] = {"exp5_var_coverage.csv": [], "exp5_vol_targeting.csv": [], "exp5_ce_gains.csv": []}
    for asset in config.ASSETS:
        for name, rows in zip(tables, evaluate(asset)):
            tables[name] += rows
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name, rows in tables.items():
            t = pd.DataFrame(rows)
            t.to_csv(config.RESULTS_DIR / name, index=False)
            print(t.to_string(index=False))


if __name__ == "__main__":
    main()
