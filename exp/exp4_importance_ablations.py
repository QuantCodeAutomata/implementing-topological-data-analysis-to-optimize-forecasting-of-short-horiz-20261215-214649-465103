"""Experiment 4: feature importances and specification ablations (Sec. 9.5; Fig. 9).

Run: python -m exp.exp4_importance_ablations
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.dataset import build_dataset  # noqa: E402
from src.evaluation import dm_test, model_losses, pct_reduction, verdict  # noqa: E402
from src.models import training_importance  # noqa: E402
from src.pipeline import get_forecasts  # noqa: E402

log = logging.getLogger(__name__)

FULL, NOFLAG, TDA4 = "XGBoost+RVrob+TDA", "XGBoost+RVrob+TDA (no flag)", "XGBoost+RVrob+TDA4"
CONTROL, HAR_CONTROL, HAR_TDA = "XGBoost+RVrob", "HAR+RVrob", "HAR+RVrob+TDA"
MODELS = [CONTROL, FULL, NOFLAG, TDA4, HAR_CONTROL, HAR_TDA]

# Sec. 9.5 statements
PAPER_IMPORTANCE = {("ETH", "pe_d0"): 0.188, ("BTC", "totpers_d0"): 0.095, ("BTC", "totpers_d1"): 0.069}
PAPER_RANK = {("ETH", "pe_d0"): 2}
# (asset, base, alternative) -> (QLIKE reduction % or None, DM or None, p or None)
PAPER_ABLATION = {
    ("BTC", CONTROL, NOFLAG): (None, 8.74, None), ("ETH", CONTROL, NOFLAG): (None, 7.59, None),
    ("BTC", NOFLAG, FULL): (None, None, 0.63), ("ETH", NOFLAG, FULL): (None, None, 0.59),
    ("BTC", CONTROL, TDA4): (2.2, 7.91, None), ("ETH", CONTROL, TDA4): (3.1, 7.54, None),
    ("BTC", HAR_CONTROL, HAR_TDA): (3.3, None, None), ("ETH", HAR_CONTROL, HAR_TDA): (3.9, None, None),
}


def importance_rows(asset: str) -> tuple[list[dict], pd.Series]:
    """Training-span (2020-2021) normalized importances of XGBoost+RVrob+TDA over its 21 inputs."""
    df, _ = build_dataset(asset)
    imp = training_importance(df, FULL)
    assert len(imp) == 21, "XGBoost+RVrob+TDA has 3 HAR lags + 6 controls + 12 TDA features"
    rows = []
    for rank, (feat, val) in enumerate(imp.items(), start=1):
        p = PAPER_IMPORTANCE.get((asset, feat), np.nan)
        rows.append({"asset": asset, "feature": feat, "rank": rank, "importance": round(float(val), 4),
                     "paper_importance": p, "paper_rank": PAPER_RANK.get((asset, feat), np.nan),
                     "verdict": verdict(float(val), p) if np.isfinite(p) else ""})
    return rows, imp


def ablation_rows(asset: str) -> list[dict]:
    """QLIKE reductions and HLN-corrected DM tests of the ablated specifications."""
    fc = get_forecasts(asset, MODELS)
    q, _ = model_losses(fc, MODELS)
    rows = []
    for (a, base, alt), (p_red, p_dm, p_p) in PAPER_ABLATION.items():
        if a != asset:
            continue
        red = pct_reduction(q[base].mean(), q[alt].mean())
        stat, p = dm_test(q[base].to_numpy(), q[alt].to_numpy())
        rows.append({"asset": asset, "base": base, "alternative": alt, "n": len(q),
                     "qlike_base": round(q[base].mean(), 4), "qlike_alt": round(q[alt].mean(), 4),
                     "qlike_reduction_pct": round(red, 2), "dm": round(stat, 2), "p": p,
                     "paper_reduction_pct": p_red, "paper_dm": p_dm, "paper_p": p_p,
                     "verdict_reduction": verdict(red, p_red) if p_red is not None else "",
                     "verdict_dm": verdict(stat, p_dm) if p_dm is not None else "",
                     "verdict_insignificant": ("reproduced" if p > 0.05 else "not reproduced") if p_p is not None else ""})
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    imp_rows, abl_rows, imps = [], [], {}
    for asset in config.ASSETS:
        rows, imps[asset] = importance_rows(asset)
        imp_rows += rows
        abl_rows += ablation_rows(asset)
    fig, axes = plt.subplots(1, len(config.ASSETS), figsize=(13, 6))
    for ax, asset in zip(np.atleast_1d(axes), config.ASSETS):
        imp = imps[asset].iloc[::-1]
        colors = ["tab:red" if f in config.TDA_FEATURES else "tab:blue" for f in imp.index]
        ax.barh(imp.index, imp.to_numpy(), color=colors)
        ax.set_title(f"{asset}: XGBoost+RVrob+TDA importance, 2020-2021 (red = TDA)")
        ax.set_xlabel("normalized gain importance")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "exp4_feature_importance.png", dpi=130)
    plt.close(fig)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name, rows in {"exp4_feature_importance.csv": imp_rows, "exp4_ablations.csv": abl_rows}.items():
            t = pd.DataFrame(rows)
            t.to_csv(config.RESULTS_DIR / name, index=False)
            print(t.to_string(index=False))


if __name__ == "__main__":
    main()
