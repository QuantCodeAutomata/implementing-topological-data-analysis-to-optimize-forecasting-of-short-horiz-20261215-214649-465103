"""Sensitivity check: does the XGBoost random seed change the controlled topological gain?

The paper does not state the XGBoost seed (Sec. 8.6). This check reruns the
walk-forward protocol for XGBoost+RVrob and XGBoost+RVrob+TDA on the full
sample with each seed in ``config.SENS_XGB_SEEDS`` and reports the QLIKE
reduction and the HLN-corrected Diebold-Mariano statistic of Sec. 8.6.

Run: python -m exp.sens_xgb_seed
"""

from __future__ import annotations

import logging

import pandas as pd

from src import config
from src.dataset import build_dataset
from src.evaluation import dm_test, model_losses, pct_reduction
from src.models import walk_forward

BASE, ALT = "XGBoost+RVrob", "XGBoost+RVrob+TDA"


def seed_rows(asset: str, seeds: tuple[int, ...]) -> list[dict]:
    """QLIKE of BASE and ALT and the DM test of ALT against BASE for each seed."""
    df, _ = build_dataset(asset)
    rows = []
    default_seed = config.XGB_RANDOM_STATE
    try:
        for seed in seeds:
            config.XGB_RANDOM_STATE = seed
            fc = walk_forward(df, [BASE, ALT])
            losses, _ = model_losses(fc, [BASE, ALT])
            stat, p = dm_test(losses[BASE].to_numpy(), losses[ALT].to_numpy())
            q_base, q_alt = float(losses[BASE].mean()), float(losses[ALT].mean())
            rows.append({"asset": asset, "seed": seed, "n": len(fc), "qlike_base": round(q_base, 4),
                         "qlike_alt": round(q_alt, 4), "qlike_reduction_pct": round(pct_reduction(q_base, q_alt), 2),
                         "dm": round(stat, 2), "p": p})
    finally:
        config.XGB_RANDOM_STATE = default_seed
    return rows


def main() -> None:
    """Run the seed sensitivity check for both assets and save the summary table."""
    logging.basicConfig(level=logging.WARNING)
    rows = [r for asset in config.ASSETS for r in seed_rows(asset, config.SENS_XGB_SEEDS)]
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "sens_xgb_seed.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
