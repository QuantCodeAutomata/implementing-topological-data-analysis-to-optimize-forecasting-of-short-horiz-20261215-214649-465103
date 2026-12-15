"""Unit tests of the persistent-homology features (Sec. 6, 8.4)."""

import numpy as np
import pytest

from src import config
from src.topology import (FEATURE_NAMES, bottleneck_distance, compute_tda_features, diagram_summaries,
                          embed_returns, landscape_l2, persistence_diagrams, persistence_entropy,
                          prepare_window, wasserstein_p)


def test_embedding_shape_and_order() -> None:
    r = np.arange(10.0)
    X = embed_returns(r)
    assert X.shape == (8, 3)
    assert set(X[0]) == {0.0, 1.0, 2.0}


def test_prepare_window_clips_scales_and_flags() -> None:
    r, degenerate = prepare_window(np.array([0.5, -0.5, 0.001] + [0.0] * 10))
    assert r.max() == pytest.approx(20.0) and r.min() == pytest.approx(-20.0)
    assert degenerate  # only 4 distinct values
    _, degenerate = prepare_window(np.random.default_rng(0).normal(0, 1e-3, 60))
    assert not degenerate


def test_circle_has_one_significant_loop() -> None:
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    d0, d1 = persistence_diagrams(pts)
    assert np.isfinite(d0).all() and len(d0) == 39  # essential class removed
    s = diagram_summaries(d0, d1)
    assert s["nsig_d1"] == 1.0
    assert s["maxpers_d1"] > 1.0


def test_wasserstein_properties() -> None:
    a = np.array([[0.0, 1.0], [0.2, 0.5]])
    b = np.array([[0.0, 1.2]])
    assert wasserstein_p(a, a) == pytest.approx(0.0)
    assert wasserstein_p(a, b) == pytest.approx(wasserstein_p(b, a))
    # known answer: match (0,1)->(0,1.2) cost 0.2^2, (0.2,0.5)->diagonal cost 0.15^2
    assert wasserstein_p(a, b) == pytest.approx(np.sqrt(0.2 ** 2 + 0.15 ** 2))
    assert wasserstein_p(a, np.empty((0, 2))) == pytest.approx(np.sqrt(0.5 ** 2 + 0.15 ** 2))
    assert bottleneck_distance(a, b) <= wasserstein_p(a, b) + 1e-12


def test_entropy_and_landscape() -> None:
    d = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert persistence_entropy(d) == pytest.approx(np.log(2))
    assert persistence_entropy(np.empty((0, 2))) == 0.0
    # single tent of half-width 0.5: integral of tent^2 = 2 * 0.5^3 / 3
    assert landscape_l2(np.array([[0.0, 1.0]]), grid_points=20001) == pytest.approx(np.sqrt(2 * 0.125 / 3), rel=1e-4)
    # total persistence scales linearly with the returns (scale dependence, Sec. 8.5)
    rng = np.random.default_rng(1)
    X = embed_returns(rng.normal(size=60))
    d0, _ = persistence_diagrams(X)
    d0b, _ = persistence_diagrams(2 * X)
    assert diagram_summaries(d0b, np.empty((0, 2)))["totpers_d0"] == pytest.approx(2 * diagram_summaries(d0, np.empty((0, 2)))["totpers_d0"])


def test_compute_features_degenerate_and_change_reference() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0, 1e-3, 600)
    r[200:270] = 0.0  # flat stretch -> degenerate windows
    log_close = np.r_[0.0, np.cumsum(r)]
    positions = np.arange(65, 600, 5)
    feats = compute_tda_features(log_close, positions, n_jobs=1, chunk=40)
    col = {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert feats.shape == (len(positions), 12)
    deg = feats[:, col["degenerate"]] == 1.0
    assert deg.any()
    assert np.all(feats[deg][:, [col[c] for c in FEATURE_NAMES if c != "degenerate"]] == 0.0)
    # same output irrespective of chunking (causal, warm-up handled)
    feats1 = compute_tda_features(log_close, positions, n_jobs=1, chunk=10_000)
    assert np.allclose(np.nan_to_num(feats), np.nan_to_num(feats1))
    # no look-ahead: changing future prices leaves earlier features unchanged
    lc2 = log_close.copy()
    lc2[400:] += np.cumsum(rng.normal(0, 5e-3, len(lc2) - 400))
    feats2 = compute_tda_features(lc2, positions, n_jobs=1)
    early = positions < 400
    assert np.allclose(np.nan_to_num(feats1[early]), np.nan_to_num(feats2[early]))
    assert config.TDA_FEATURES_HAR == ["w2_d1", "pe_d1", "maxpers_d1", "nsig_d1"]
