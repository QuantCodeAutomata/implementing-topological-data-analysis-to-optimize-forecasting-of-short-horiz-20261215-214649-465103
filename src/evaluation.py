"""Forecast losses, Diebold-Mariano tests and economic-value metrics (Sec. 8.6, 9.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def qlike(rv: np.ndarray, rv_hat: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE l_t = RV/RV_hat - ln(RV/RV_hat) - 1 (Sec. 8.6); >= 0, zero iff RV_hat = RV."""
    ratio = np.asarray(rv, dtype=float) / np.asarray(rv_hat, dtype=float)
    return ratio - np.log(ratio) - 1.0


def mse_log(rv: np.ndarray, rv_hat: np.ndarray) -> np.ndarray:
    """Per-observation squared log error (ln RV - ln RV_hat)^2 (Sec. 8.6)."""
    return (np.log(rv) - np.log(rv_hat)) ** 2


def model_losses(fc: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-observation QLIKE and MSE-log of each model's exp(predicted log-RV) against ``rv_target``."""
    rv = fc["rv_target"].to_numpy()
    q = pd.DataFrame({m: qlike(rv, np.exp(fc[m].to_numpy())) for m in models}, index=fc.index)
    e = pd.DataFrame({m: mse_log(rv, np.exp(fc[m].to_numpy())) for m in models}, index=fc.index)
    return q, e


def dm_test(loss_base: np.ndarray, loss_alt: np.ndarray, h: int = config.TARGET_BARS) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction (Sec. 8.6).

    d_t = loss_base - loss_alt (positive DM: the alternative is more accurate).
    Long-run variance: HAC with Bartlett weights truncated at h-1 lags.
    DM* = sqrt((N + 1 - 2h + h(h-1)/N)/N) * DM, compared with Student's t(N-1);
    returns (DM*, two-sided p-value).
    """
    d = np.asarray(loss_base, dtype=float) - np.asarray(loss_alt, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2 * h:
        raise ValueError("too few observations for the DM test")
    u = d - d.mean()
    lrv = u @ u / n
    for k in range(1, h):
        lrv += 2.0 * (1.0 - k / h) * (u[k:] @ u[:-k]) / n
    dm = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(hln * dm)
    return stat, float(2.0 * stats.t.sf(abs(stat), df=n - 1))


def pct_reduction(base: float, alt: float) -> float:
    """Percentage loss reduction of ``alt`` relative to ``base`` (positive = improvement)."""
    return 100.0 * (base - alt) / base


def non_overlapping(fc: pd.DataFrame) -> pd.DataFrame:
    """Rows at 30-minute clock boundaries (minute % 30 == 0): non-overlapping 30-minute periods (Sec. 9.6)."""
    return fc[fc.index.minute % 30 == 0]


def var_violation_rate(ret: np.ndarray, var_30m: np.ndarray, alpha: float) -> float:
    """Share of periods with r_{t,t+30} < z_alpha * sigma_hat_t (parametric normal VaR, Sec. 9.6)."""
    z = stats.norm.ppf(alpha)
    return float(np.mean(np.asarray(ret) < z * np.sqrt(np.asarray(var_30m))))


def vol_target_returns(ret: np.ndarray, var_30m: np.ndarray) -> np.ndarray:
    """Strategy returns R_t = min(cap, sigma*/sigma_hat_t) r_{t,t+30} with sigma* = 0.40/sqrt(17520) (Sec. 9.6)."""
    sigma_star = config.VOL_TARGET_ANNUAL / np.sqrt(config.PERIODS_PER_YEAR)
    w = np.minimum(config.LEVERAGE_CAP, sigma_star / np.sqrt(np.asarray(var_30m)))
    return w * np.asarray(ret)


def annualized_stats(strategy_returns: np.ndarray) -> dict[str, float]:
    """Annualized mean, variance and volatility of 30-minute strategy returns (17,520 periods per year)."""
    r = np.asarray(strategy_returns, dtype=float)
    ppy = config.PERIODS_PER_YEAR
    return {"mean": float(ppy * r.mean()), "variance": float(ppy * r.var(ddof=1)),
            "vol": float(np.sqrt(ppy) * r.std(ddof=1))}


def certainty_equivalent(mean: float, variance: float, gamma: float) -> float:
    """Quadratic-utility certainty equivalent CE = mu - gamma/2 sigma^2 (Sec. 9.6)."""
    return mean - 0.5 * gamma * variance


def verdict(ours: float, paper: float) -> str:
    """Comparison rule: within 10% of the paper's value with the same sign -> 'reproduced';
    opposite sign or more than 50% off -> 'not reproduced'; otherwise 'partially reproduced'."""
    if not np.isfinite(ours):
        return "not reproduced"
    if np.sign(ours) != np.sign(paper) or abs(ours - paper) > 0.5 * abs(paper):
        return "not reproduced"
    return "reproduced" if abs(ours - paper) <= 0.1 * abs(paper) else "partially reproduced"
