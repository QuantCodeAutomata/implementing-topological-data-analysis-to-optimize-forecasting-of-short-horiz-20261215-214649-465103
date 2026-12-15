"""Persistent-homology features of one-minute return windows (Sec. 6, 8.4).

Each trailing 60-minute window of one-minute log-returns is clipped at +/-20%,
scaled to percent, Takens-embedded in R^3 (m = 3, tau = 1) and passed to
Ripser (Vietoris-Rips, Z_2, degrees 0 and 1). Infinite (essential) classes are
dropped. Twelve summaries are extracted per window (Sec. 8.4).
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from persim import bottleneck  # persim bottleneck distance (l_inf ground metric, Def. 6.1)
from ripser import ripser  # ripser.py Vietoris-Rips persistent homology
from scipy.optimize import linear_sum_assignment

from src import config

FEATURE_NAMES = list(config.TDA_FEATURES)


def embed_returns(returns: np.ndarray, m: int = config.EMBED_DIM, tau: int = config.EMBED_DELAY) -> np.ndarray:
    """Takens delay embedding x_i = (r_i, r_{i-tau}, ..., r_{i-(m-1)tau}) (Sec. 8.4)."""
    r = np.asarray(returns, dtype=float)
    span = (m - 1) * tau
    if len(r) <= span:
        return np.empty((0, m))
    cols = [r[span - j * tau: len(r) - j * tau] for j in range(m)]
    return np.column_stack(cols)


def prepare_window(log_returns: np.ndarray) -> tuple[np.ndarray, bool]:
    """Clip at +/-RETURN_CLIP, scale to percent; flag windows with < 8 distinct values."""
    r = np.asarray(log_returns, dtype=float)
    r = r[np.isfinite(r)]
    r = np.clip(r, -config.RETURN_CLIP, config.RETURN_CLIP) * config.RETURN_SCALE
    degenerate = len(np.unique(r)) < config.MIN_DISTINCT_RETURNS
    return r, degenerate


def persistence_diagrams(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite degree-0 and degree-1 Vietoris-Rips diagrams over Z_2."""
    dgms = ripser(points, maxdim=1, coeff=config.HOMOLOGY_COEFF)["dgms"]
    d0, d1 = (d[np.isfinite(d[:, 1])] for d in dgms[:2])
    return d0.reshape(-1, 2), d1.reshape(-1, 2)


def wasserstein_p(dgm_a: np.ndarray, dgm_b: np.ndarray, p: float = config.WASSERSTEIN_P) -> float:
    """p-Wasserstein distance with the l_inf ground metric (Def. 6.2).

    Custom implementation (paper Def. 6.2): optimal bijection of
    D_a u Delta -> D_b u Delta; a point matched to the diagonal costs
    (d - b)/2. persim.wasserstein is not used because it fixes p = 1 with the
    Euclidean ground metric.
    """
    a = np.asarray(dgm_a, dtype=float).reshape(-1, 2)
    b = np.asarray(dgm_b, dtype=float).reshape(-1, 2)
    da = (a[:, 1] - a[:, 0]) / 2.0
    db = (b[:, 1] - b[:, 0]) / 2.0
    if len(a) == 0 or len(b) == 0:
        return float((np.sum(da ** p) + np.sum(db ** p)) ** (1.0 / p))
    m, n = len(a), len(b)
    big = 1e18
    cost = np.zeros((m + n, m + n))
    cost[:m, :n] = np.max(np.abs(a[:, None, :] - b[None, :, :]), axis=2) ** p
    ur = np.full((m, m), big)
    np.fill_diagonal(ur, da ** p)
    cost[:m, n:] = ur
    ll = np.full((n, n), big)
    np.fill_diagonal(ll, db ** p)
    cost[m:, :n] = ll
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum() ** (1.0 / p))


def bottleneck_distance(dgm_a: np.ndarray, dgm_b: np.ndarray) -> float:
    """W_inf (Def. 6.1) via persim.bottleneck; handles empty diagrams directly."""
    a = np.asarray(dgm_a, dtype=float).reshape(-1, 2)
    b = np.asarray(dgm_b, dtype=float).reshape(-1, 2)
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0 or len(b) == 0:
        c = a if len(a) else b
        return float(np.max((c[:, 1] - c[:, 0]) / 2.0))
    return float(bottleneck(a, b))


def persistence_entropy(dgm: np.ndarray) -> float:
    """PE(D) = -sum_i p_i ln p_i with p_i = l_i / sum_j l_j (natural log); 0 if empty."""
    life = np.asarray(dgm, dtype=float).reshape(-1, 2)
    life = life[:, 1] - life[:, 0]
    life = life[life > 0]
    if life.size == 0:
        return 0.0
    prob = life / life.sum()
    return float(-np.sum(prob * np.log(prob)))


def landscape_l2(dgm: np.ndarray, layers: int = config.LANDSCAPE_LAYERS,
                 grid_points: int = config.LANDSCAPE_GRID_POINTS) -> float:
    """L2 norm of the first ``layers`` persistence-landscape functions (Sec. 8.4).

    lambda_k(x) is the k-th largest tent value max(0, min(x - b, d - x)); the
    squared layers are integrated (trapezoid rule) on a uniform grid over the
    diagram support [min b, max d].
    """
    d = np.asarray(dgm, dtype=float).reshape(-1, 2)
    d = d[d[:, 1] > d[:, 0]]
    if len(d) == 0:
        return 0.0
    x = np.linspace(d[:, 0].min(), d[:, 1].max(), grid_points)
    tents = np.maximum(0.0, np.minimum(x[None, :] - d[:, :1], d[:, 1:] - x[None, :]))
    k = min(layers, len(d))
    top = -np.sort(-tents, axis=0)[:k]
    return float(np.sqrt(np.sum(np.trapz(top ** 2, x, axis=1))))


def diagram_summaries(d0: np.ndarray, d1: np.ndarray) -> dict[str, float]:
    """Within-window summaries of Sec. 8.4 (everything except change distances)."""
    l0 = d0[:, 1] - d0[:, 0]
    l1 = d1[:, 1] - d1[:, 0]
    return {
        "pe_d0": persistence_entropy(d0),
        "pe_d1": persistence_entropy(d1),
        "maxpers_d1": float(l1.max()) if l1.size else 0.0,
        "totpers_d0": float(l0.sum()),
        "totpers_d1": float(l1.sum()),
        "nsig_d1": float(np.sum(l1 > config.SIGNIFICANT_LOOP_THETA)),
        "land_d0": landscape_l2(d0),
        "land_d1": landscape_l2(d1),
    }


def _window_returns(log_close: np.ndarray, pos: int, width: int) -> np.ndarray:
    """One-minute log-returns of the bars stamped in [pos-width, pos) (positions on the minute grid)."""
    seg = log_close[pos - width - 1: pos]
    return np.diff(seg)


def _features_block(log_close: np.ndarray, positions: np.ndarray, n_out: int) -> np.ndarray:
    """Features for ``positions``; the leading ``len(positions) - n_out`` are warm-up only.

    Degenerate windows emit zeros and flag 1; change distances are measured
    against the most recent non-degenerate diagram (Sec. 8.4). Distances of
    the first window with no earlier non-degenerate diagram are NaN.
    """
    width = config.TDA_WINDOW_MIN
    out = np.full((len(positions), len(FEATURE_NAMES)), np.nan)
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}
    prev = None
    for i, pos in enumerate(positions):
        if pos - width - 1 < 0:
            continue
        r, degenerate = prepare_window(_window_returns(log_close, pos, width))
        if degenerate:
            out[i] = 0.0
            out[i, col["degenerate"]] = 1.0
            continue
        d0, d1 = persistence_diagrams(embed_returns(r))
        row = diagram_summaries(d0, d1)
        row["degenerate"] = 0.0
        if prev is not None:
            row["w2_d1"] = wasserstein_p(d1, prev[1])
            row["w2_d0"] = wasserstein_p(d0, prev[0])
            row["winf_d1"] = bottleneck_distance(d1, prev[1])
        for name, value in row.items():
            out[i, col[name]] = value
        prev = (d0, d1)
    return out[len(positions) - n_out:]


def compute_tda_features(log_close: np.ndarray, positions: np.ndarray,
                         n_jobs: int = config.TDA_N_JOBS, chunk: int = 4000,
                         warmup: int = 288) -> np.ndarray:
    """Twelve TDA features (columns ``FEATURE_NAMES``) for every grid position.

    ``log_close`` is ln(close) on a complete one-minute grid (NaN for absent
    minutes); ``positions`` are the minute-grid indices of the grid times t,
    increasing and equally spaced. Chunks are processed in parallel; each
    starts ``warmup`` grid steps early so that its first change distance uses
    the preceding non-degenerate diagram.
    """
    positions = np.asarray(positions, dtype=np.int64)
    if positions.size == 0:
        return np.empty((0, len(FEATURE_NAMES)))
    tasks = []
    for s in range(0, len(positions), chunk):
        e = min(s + chunk, len(positions))
        w0 = max(0, s - warmup)
        lo = max(0, positions[w0] - config.TDA_WINDOW_MIN - 1)
        hi = positions[e - 1] + 1
        tasks.append((log_close[lo:hi], positions[w0:e] - lo, e - s))
    blocks = Parallel(n_jobs=n_jobs)(delayed(_features_block)(lc, pos, n) for lc, pos, n in tasks)
    return np.vstack(blocks)
