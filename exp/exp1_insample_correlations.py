"""Experiment 1: in-sample topological signal co-movement and frequency-confound correlations (Sec. 8.5, 9.1, Fig. 6).

Run: python -m exp.exp1_insample_correlations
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
from src.evaluation import verdict  # noqa: E402

log = logging.getLogger(__name__)

# Values reported in Sec. 9.1 / 8.5
PAPER = {
    ("BTC", "corr(W2_D1, fwd 30m log-RV)"): 0.60,
    ("BTC", "corr(TotPers_D0, trailing 60m log 1m-RV)"): 0.83,
    ("ETH", "corr(TotPers_D0, trailing 60m log 1m-RV)"): 0.70,
}

STRESS_BANDS = [
    ("May 2021 sell-off", config.MAY2021_START, config.MAY2021_END),
    ("Terra/Luna", config.TERRA_START, config.TERRA_END),
    ("FTX", config.FTX_START, config.FTX_END),
]


def correlations(df: pd.DataFrame, asset: str) -> list[dict]:
    """Pearson correlations on all usable rows and on non-degenerate rows only."""
    rows = []
    pairs = {"corr(W2_D1, fwd 30m log-RV)": ("w2_d1", "y"),
             "corr(TotPers_D0, trailing 60m log 1m-RV)": ("totpers_d0", "rv1_60"),
             "corr(W2_D1, trailing 60m log 1m-RV)": ("w2_d1", "rv1_60"),
             "corr(TotPers_D0, fwd 30m log-RV)": ("totpers_d0", "y")}
    for name, (a, b) in pairs.items():
        for subset, mask in (("all windows", pd.Series(True, index=df.index)),
                             ("non-degenerate", df["degenerate"] == 0)):
            d = df.loc[mask, [a, b]].dropna()
            r = float(d[a].corr(d[b]))
            paper = PAPER.get((asset, name))
            rows.append({"asset": asset, "metric": name, "sample": subset, "n": len(d), "ours": round(r, 4),
                         "paper": paper,
                         "verdict": verdict(r, paper) if paper is not None and subset == "all windows" else ""})
    return rows


def plot_btc(df: pd.DataFrame) -> None:
    """Fig. 6: hourly-averaged sqrt(RV_hat) (percent) and W2(D1(t), D1(t-1)) for BTC with stress bands."""
    hourly = pd.DataFrame({"vol_pct": 100 * np.sqrt(df["rv_target"]), "w2": df["w2_d1"]}).resample("1h").mean()
    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax1.plot(hourly.index, hourly["vol_pct"], color="tab:blue", lw=0.4, label=r"$\sqrt{\widehat{RV}}$ (%, 5-min, hourly mean)")
    ax1.set_ylabel(r"$\sqrt{\widehat{RV}}$ (%)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(hourly.index, hourly["w2"], color="tab:red", lw=0.4, alpha=0.7, label=r"$W_2(D_1(t), D_1(t-1))$ (hourly mean)")
    ax2.set_ylabel(r"$W_2(D_1(t), D_1(t-1))$", color="tab:red")
    for (label, s, e), c in zip(STRESS_BANDS, ["grey", "orange", "purple"]):
        ax1.axvspan(pd.Timestamp(s, tz="UTC"), pd.Timestamp(e, tz="UTC"), color=c, alpha=0.25, label=label)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax1.set_title("BTC: realized volatility and degree-1 topological change, 2020-2023")
    ax1.set_xlabel("Date (UTC)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "exp1_btc_w2_vs_vol.png", dpi=130)
    plt.close(fig)


def stress_spikes(df: pd.DataFrame, asset: str) -> list[dict]:
    """Mean and 99th percentile of W2_D1 inside each stress band relative to the full-sample median."""
    med = float(df["w2_d1"].median())
    out = []
    for label, s, e in STRESS_BANDS:
        w = df.loc[pd.Timestamp(s, tz="UTC"):pd.Timestamp(e, tz="UTC"), "w2_d1"]
        out.append({"asset": asset, "episode": label, "n": len(w), "w2_d1_mean": round(float(w.mean()), 4),
                    "w2_d1_p99": round(float(w.quantile(0.99)), 4), "full_sample_median": round(med, 4),
                    "mean_over_median": round(float(w.mean()) / med, 3)})
    out.append({"asset": asset, "episode": "full sample", "n": int(df["w2_d1"].notna().sum()),
                "w2_d1_mean": round(float(df["w2_d1"].mean()), 4), "w2_d1_p99": round(float(df["w2_d1"].quantile(0.99)), 4),
                "full_sample_median": round(med, 4), "mean_over_median": round(float(df["w2_d1"].mean()) / med, 3)})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    corr_rows, spike_rows = [], []
    for asset in config.ASSETS:
        df, meta = build_dataset(asset)
        log.info("%s: %d rows %s..%s, degenerate share %.4f", asset, len(df), meta["first"], meta["last"],
                 meta["degenerate_share"])
        corr_rows += correlations(df, asset)
        spike_rows += stress_spikes(df, asset)
        if asset == "BTC":
            plot_btc(df)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(config.RESULTS_DIR / "exp1_correlations.csv", index=False)
    pd.DataFrame(spike_rows).to_csv(config.RESULTS_DIR / "exp1_stress_spikes.csv", index=False)
    print(corr.to_string(index=False))
    print(pd.DataFrame(spike_rows).to_string(index=False))


if __name__ == "__main__":
    main()
