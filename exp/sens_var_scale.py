"""Sensitivity check: variance scale of the Sec. 9.6 VaR and volatility-targeting exercises.

RV_hat_n (Sec. 8.2) is the average variance of a five-minute bar, while Sec. 9.6
annualizes with 17,520 thirty-minute periods per year; the paper does not state
how the forecast is put on the 30-minute scale. This check evaluates the VaR
violation rates and the realized volatility of the 40% target strategy for each
factor in ``config.SENS_VAR_SCALES`` and reports the ratio of the mean squared
realized 30-minute return to the mean 30-minute target variance.

Run: python -m exp.sens_var_scale
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config
from src.evaluation import annualized_stats, non_overlapping, var_violation_rate, vol_target_returns
from src.pipeline import get_forecasts

MODELS = ["XGBoost+RVrob", "XGBoost+RVrob+TDA"]


def scale_rows(asset: str, scales: tuple[int, ...]) -> list[dict]:
    """VaR violation rates (%) and realized strategy volatility (%) per model and variance scale."""
    fc = non_overlapping(get_forecasts(asset, MODELS)).dropna(subset=["ret30"])
    ret = fc["ret30"].to_numpy()
    ratio = float(np.mean(ret ** 2) / np.mean(config.VAR_SCALE_TO_30M * fc["rv_target"].to_numpy()))
    rows = []
    for scale in scales:
        for m in MODELS:
            var_30m = scale * np.exp(fc[m].to_numpy())
            st = annualized_stats(vol_target_returns(ret, var_30m))
            rows.append({"asset": asset, "model": m, "variance_scale": scale, "n": len(fc),
                         "var_1pct_violation_pct": round(100 * var_violation_rate(ret, var_30m, 0.01), 2),
                         "var_5pct_violation_pct": round(100 * var_violation_rate(ret, var_30m, 0.05), 2),
                         "realized_vol_pct": round(100 * st["vol"], 2),
                         "mean_sq_return_over_30m_target": round(ratio, 3)})
    return rows


def main() -> None:
    """Run the variance-scale check for both assets and save the summary table."""
    logging.basicConfig(level=logging.WARNING)
    rows = [r for asset in config.ASSETS for r in scale_rows(asset, config.SENS_VAR_SCALES)]
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "sens_var_scale.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
