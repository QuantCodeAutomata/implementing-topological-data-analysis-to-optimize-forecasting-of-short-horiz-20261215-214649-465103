"""Experiment 2: out-of-sample forecasting and the frequency-confound control ladder (Sec. 8.6, 9.2, 9.3; Tables 2-3, Fig. 7).

Run: python -m exp.exp2_forecast_ladder
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.evaluation import dm_test, model_losses, pct_reduction, verdict  # noqa: E402
from src.models import LADDER  # noqa: E402
from src.pipeline import get_forecasts  # noqa: E402

log = logging.getLogger(__name__)

# Table 2 (QLIKE, MSE-log) for the HAR ladder rungs reported there
PAPER_LOSSES = {
    ("BTC", "HAR-RV"): (0.6388, 0.7250), ("BTC", "HAR+TDA"): (0.6000, 0.7298),
    ("BTC", "HAR+RV1"): (0.6483, 0.7218), ("BTC", "HAR+RV1+TDA"): (0.6116, 0.7214),
    ("ETH", "HAR-RV"): (1.0350, 1.1065), ("ETH", "HAR+TDA"): (0.9608, 1.1127),
    ("ETH", "HAR+RV1"): (1.0292, 1.1082), ("ETH", "HAR+RV1+TDA"): (0.9599, 1.1111),
}
# Percentage QLIKE reductions stated in Sec. 9.2-9.3: (asset, base, alternative) -> (% reduction, DM or None)
PAPER_STEPS = {
    ("BTC", "HAR-RV", "HAR+TDA"): (6.1, None), ("BTC", "XGBoost", "XGBoost+TDA"): (6.9, None),
    ("ETH", "HAR-RV", "HAR+TDA"): (7.2, None), ("ETH", "XGBoost", "XGBoost+TDA"): (14.1, None),
    ("BTC", "XGBoost", "XGBoost+RVrob"): (7.4, None), ("ETH", "XGBoost", "XGBoost+RVrob"): (10.0, None),
    ("BTC", "HAR+RVrob", "HAR+RVrob+TDA"): (3.30, 9.85), ("BTC", "XGBoost+RVrob", "XGBoost+RVrob+TDA"): (3.25, 8.94),
    ("ETH", "HAR+RVrob", "HAR+RVrob+TDA"): (3.9, 7.57), ("ETH", "XGBoost+RVrob", "XGBoost+RVrob+TDA"): (5.9, 7.84),
}
# Ladder comparisons tested with the HLN-corrected DM test (Table 3)
DM_PAIRS = [
    ("HAR-RV", "HAR+TDA"), ("HAR-RV", "HAR+RV1"), ("HAR+RV1", "HAR+RV1+TDA"), ("HAR-RV", "HAR+RVrob"),
    ("HAR+RVrob", "HAR+RVrob+TDA"),
    ("XGBoost", "XGBoost+TDA"), ("XGBoost", "XGBoost+RV1"), ("XGBoost+RV1", "XGBoost+RV1+TDA"),
    ("XGBoost", "XGBoost+RVrob"), ("XGBoost+RVrob", "XGBoost+RVrob+TDA"),
]


def loss_table(fc: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Mean QLIKE and MSE-log of every ladder model with the Table 2 values where reported."""
    q, e = model_losses(fc, LADDER)
    rows = []
    for m in LADDER:
        pq, pe = PAPER_LOSSES.get((asset, m), (np.nan, np.nan))
        rows.append({"asset": asset, "model": m, "n": len(fc), "qlike": round(q[m].mean(), 4),
                     "mse_log": round(e[m].mean(), 4), "paper_qlike": pq, "paper_mse_log": pe,
                     "verdict_qlike": verdict(q[m].mean(), pq) if np.isfinite(pq) else "",
                     "verdict_mse_log": verdict(e[m].mean(), pe) if np.isfinite(pe) else ""})
    return pd.DataFrame(rows)


def dm_table(fc: pd.DataFrame, asset: str) -> pd.DataFrame:
    """QLIKE and MSE-log reductions and HLN-corrected DM statistics for each ladder step."""
    q, e = model_losses(fc, LADDER)
    rows = []
    for base, alt in DM_PAIRS:
        stat, p = dm_test(q[base].to_numpy(), q[alt].to_numpy())
        stat_e, p_e = dm_test(e[base].to_numpy(), e[alt].to_numpy())
        red = pct_reduction(q[base].mean(), q[alt].mean())
        paper_red, paper_dm = PAPER_STEPS.get((asset, base, alt), (np.nan, None))
        rows.append({"asset": asset, "base": base, "alternative": alt,
                     "qlike_reduction_pct": round(red, 2), "dm_qlike": round(stat, 2), "p_qlike": p,
                     "mse_log_reduction_pct": round(pct_reduction(e[base].mean(), e[alt].mean()), 2),
                     "dm_mse_log": round(stat_e, 2), "p_mse_log": p_e,
                     "paper_qlike_reduction_pct": paper_red, "paper_dm_qlike": paper_dm,
                     "verdict_reduction": verdict(red, paper_red) if np.isfinite(paper_red) else "",
                     "verdict_dm": verdict(stat, paper_dm) if paper_dm is not None else ""})
    return pd.DataFrame(rows)


def plot_ladder(losses: pd.DataFrame) -> None:
    """Fig. 7-style bar chart of out-of-sample QLIKE along the control ladder for both assets."""
    fig, axes = plt.subplots(1, len(config.ASSETS), figsize=(14, 5))
    for ax, asset in zip(np.atleast_1d(axes), config.ASSETS):
        sub = losses[losses["asset"] == asset]
        colors = ["tab:blue" if m.startswith("HAR") else "tab:green" for m in sub["model"]]
        ax.barh(sub["model"], sub["qlike"], color=colors)
        ax.invert_yaxis()
        ax.set_xlim(0.9 * sub["qlike"].min(), 1.02 * sub["qlike"].max())
        ax.set_title(f"{asset}: OOS QLIKE 2022-2023 (blue HAR, green XGBoost)")
        ax.set_xlabel("mean QLIKE")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "exp2_qlike_ladder.png", dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    losses, dms, info = [], [], []
    for asset in config.ASSETS:
        fc = get_forecasts(asset, LADDER)
        log.info("%s: %d OOS rows %s..%s", asset, len(fc), fc.index[0], fc.index[-1])
        info.append({"asset": asset, "oos_rows": len(fc), "first": str(fc.index[0]), "last": str(fc.index[-1])})
        losses.append(loss_table(fc, asset))
        dms.append(dm_table(fc, asset))
    losses_df, dm_df = pd.concat(losses), pd.concat(dms)
    losses_df.to_csv(config.RESULTS_DIR / "exp2_losses.csv", index=False)
    dm_df.to_csv(config.RESULTS_DIR / "exp2_dm_tests.csv", index=False)
    pd.DataFrame(info).to_csv(config.RESULTS_DIR / "exp2_oos_sample.csv", index=False)
    plot_ladder(losses_df)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(losses_df.to_string(index=False))
        print(dm_df.to_string(index=False))


if __name__ == "__main__":
    main()
