"""Experiment 3: turbulent regimes and the June 2023 SEC structural break (Sec. 9.4; Table 4, Fig. 8).

Run: python -m exp.exp3_regimes
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.dataset import build_dataset, daily_volume  # noqa: E402
from src.evaluation import dm_test, model_losses, pct_reduction, verdict  # noqa: E402
from src.pipeline import get_forecasts  # noqa: E402

log = logging.getLogger(__name__)

MODELS = ["HAR-RV", "HAR+RVrob", "HAR+RVrob+TDA", "XGBoost", "XGBoost+RVrob", "XGBoost+RVrob+TDA"]
BASE, ALT = "XGBoost+RVrob", "XGBoost+RVrob+TDA"
REGIMES = {"Terra/Luna": (config.TERRA_START, config.TERRA_END), "FTX": (config.FTX_START, config.FTX_END)}

# Table 4 values stated in Sec. 9.4: (asset, regime, model) -> mean QLIKE
PAPER_REGIME = {
    ("BTC", "Terra/Luna", "XGBoost+RVrob"): 0.5025, ("BTC", "Terra/Luna", "XGBoost+RVrob+TDA"): 0.4765,
    ("ETH", "Terra/Luna", "XGBoost+RVrob"): 0.5492, ("ETH", "Terra/Luna", "XGBoost+RVrob+TDA"): 0.5250,
    ("BTC", "FTX", "XGBoost+RVrob"): 0.5477, ("BTC", "FTX", "XGBoost+RVrob+TDA"): 0.5446,
    ("ETH", "FTX", "XGBoost+RVrob"): 1.2199, ("ETH", "FTX", "XGBoost+RVrob+TDA"): 1.1846,
    ("ETH", "FTX", "HAR+RVrob"): 1.2816, ("ETH", "FTX", "HAR+RVrob+TDA"): 1.3127,
}
PAPER_CUM = {"BTC": 4100.0, "ETH": 11800.0}  # cumulative QLIKE improvement by 2024-01 (Fig. 8)
# (asset, sub-period) -> (QLIKE reduction %, DM); volume drop % after the break
PAPER_BREAK = {("BTC", "pre"): (3.9, 8.5), ("BTC", "post"): (1.0, 3.1),
               ("ETH", "pre"): (7.5, 7.3), ("ETH", "post"): (2.1, 3.1)}
PAPER_VOLUME_DROP = {"BTC": 82.0, "ETH": 90.0}


def regime_table(q: pd.DataFrame, asset: str) -> list[dict]:
    """Mean QLIKE of the six models inside each crash window (Table 4)."""
    rows = []
    for regime, (s, e) in REGIMES.items():
        sub = q.loc[pd.Timestamp(s, tz="UTC"):pd.Timestamp(e, tz="UTC")]
        best = sub[MODELS].mean().idxmin()
        for m in MODELS:
            paper = PAPER_REGIME.get((asset, regime, m), np.nan)
            ours = float(sub[m].mean())
            rows.append({"asset": asset, "regime": regime, "model": m, "n": len(sub), "qlike": round(ours, 4),
                         "paper_qlike": paper, "lowest_in_cell": m == best,
                         "verdict": verdict(ours, paper) if np.isfinite(paper) else ""})
    return rows


def break_table(q: pd.DataFrame, asset: str, df: pd.DataFrame) -> list[dict]:
    """TDA gain and DM statistic of XGBoost+RVrob+TDA vs XGBoost+RVrob before and after the SEC break,
    with venue liquidity diagnostics (median daily volume, flat one-minute bar share, degenerate windows)."""
    brk = pd.Timestamp(config.SEC_BREAK, tz="UTC")
    vol = daily_volume(asset)
    oos = df.loc[q.index]
    rows = []
    for label, mask, vmask in (("pre", q.index < brk, (vol.index >= pd.Timestamp(config.OOS_START, tz="UTC")) & (vol.index < brk)),
                               ("post", q.index >= brk, vol.index >= brk)):
        sub = q[mask]
        red = pct_reduction(sub[BASE].mean(), sub[ALT].mean())
        stat, p = dm_test(sub[BASE].to_numpy(), sub[ALT].to_numpy())
        p_red, p_dm = PAPER_BREAK[(asset, label)]
        rows.append({"asset": asset, "period": label, "n": int(mask.sum()),
                     "qlike_base": round(sub[BASE].mean(), 4), "qlike_tda": round(sub[ALT].mean(), 4),
                     "qlike_reduction_pct": round(red, 2), "dm": round(stat, 2), "p": p,
                     "paper_reduction_pct": p_red, "paper_dm": p_dm,
                     "verdict_reduction": verdict(red, p_red), "verdict_dm": verdict(stat, p_dm),
                     "median_daily_volume": float(vol[vmask].median()),
                     "flat_minute_share": round(float(oos.loc[mask, "flat_share_60"].mean()), 4),
                     "degenerate_window_share": round(float(oos.loc[mask, "degenerate"].mean()), 4)})
    drop = 100 * (1 - rows[1]["median_daily_volume"] / rows[0]["median_daily_volume"])
    for r in rows:
        r["volume_drop_pct"] = round(drop, 1)
        r["paper_volume_drop_pct"] = PAPER_VOLUME_DROP[asset]
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    regime_rows, break_rows, cum_rows = [], [], []
    fig, axes = plt.subplots(len(config.ASSETS), 1, figsize=(12, 7), sharex=True)
    for ax, asset in zip(np.atleast_1d(axes), config.ASSETS):
        fc = get_forecasts(asset, MODELS)
        df, _ = build_dataset(asset)
        q, _ = model_losses(fc, MODELS)
        regime_rows += regime_table(q, asset)
        break_rows += break_table(q, asset, df)
        cum = (q[BASE] - q[ALT]).cumsum()
        final = float(cum.iloc[-1])
        cum_rows.append({"asset": asset, "n": len(cum), "cumulative_qlike_improvement_end": round(final, 1),
                         "paper": PAPER_CUM[asset], "verdict": verdict(final, PAPER_CUM[asset]),
                         "gain_in_2022": round(float(cum[cum.index < pd.Timestamp("2023-01-01", tz="UTC")].iloc[-1]), 1),
                         "gain_in_2023": round(final - float(cum[cum.index < pd.Timestamp("2023-01-01", tz="UTC")].iloc[-1]), 1)})
        ax.plot(cum.index, cum.to_numpy(), lw=0.8, label=f"{asset}: sum of l(XGB+RVrob) - l(XGB+RVrob+TDA)")
        for (label, (s, e)), c in zip(REGIMES.items(), ["orange", "purple"]):
            ax.axvspan(pd.Timestamp(s, tz="UTC"), pd.Timestamp(e, tz="UTC"), color=c, alpha=0.3, label=label)
        ax.axvline(pd.Timestamp(config.SEC_BREAK, tz="UTC"), color="k", ls="--", lw=0.8, label="SEC action 2023-06-05")
        ax.set_ylabel("cumulative QLIKE gain")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title(f"{asset}: cumulative QLIKE improvement from TDA features (out-of-sample)")
    np.atleast_1d(axes)[-1].set_xlabel("Date (UTC)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "exp3_cumulative_qlike_gain.png", dpi=130)
    plt.close(fig)
    out = {"exp3_regime_qlike.csv": regime_rows, "exp3_sec_break.csv": break_rows, "exp3_cumulative_gain.csv": cum_rows}
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name, rows in out.items():
            t = pd.DataFrame(rows)
            t.to_csv(config.RESULTS_DIR / name, index=False)
            print(t.to_string(index=False))


if __name__ == "__main__":
    main()
