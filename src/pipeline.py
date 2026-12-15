"""Shared entry point: dataset -> walk-forward forecasts for every model, cached outside the repository."""

from __future__ import annotations

import logging

import pandas as pd

from src import config
from src.dataset import build_dataset
from src.models import MODEL_SPECS, walk_forward

log = logging.getLogger(__name__)

FORECAST_VERSION = "v1"


def get_forecasts(asset: str, models: list[str] | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Out-of-sample forecasts (columns ``y``, ``rv_target``, ``ret30`` and one per model) for ``asset``.

    Uses the full sample of Sec. 8.1 and all models in ``MODEL_SPECS`` by
    default. Each model's forecasts are cached separately so experiments that
    need the same model share one walk-forward run.
    """
    models = list(MODEL_SPECS) if models is None else list(models)
    cache_dir = config.FEATURE_CACHE_DIR.parent / "forecasts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = lambda m: cache_dir / f"{asset}_{m.replace('/', '_').replace(' ', '_')}_{FORECAST_VERSION}.pkl"
    todo = [m for m in models if not (use_cache and path(m).exists())]
    if todo:
        df, _ = build_dataset(asset)
        fc = walk_forward(df, todo)
        for m in todo:
            fc[["y", "rv_target", "ret30", m]].to_pickle(path(m))
    frames = [pd.read_pickle(path(m)) for m in models]
    out = frames[0][["y", "rv_target", "ret30"]].copy()
    for m, f in zip(models, frames):
        assert f.index.equals(out.index), "cached forecasts must share one OOS index"
        out[m] = f[m]
    return out
