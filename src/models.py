"""HAR-RV and XGBoost forecasting models and the expanding-window walk-forward (Sec. 8.3, 8.6)."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm  # statsmodels OLS for HAR-RV
from xgboost import XGBRegressor  # xgboost gradient-boosted trees

from src import config
from src.dataset import HAR_COLS, RV1_COLS, RVROB_COLS

log = logging.getLogger(__name__)

TDA_NO_FLAG = [f for f in config.TDA_FEATURES if f != "degenerate"]

# model name -> (model class, feature columns); Sec. 8.6 ladder plus the Sec. 9.5 ablations
MODEL_SPECS: dict[str, tuple[str, list[str]]] = {
    "HAR-RV": ("har", HAR_COLS),
    "HAR+TDA": ("har", HAR_COLS + config.TDA_FEATURES_HAR),
    "HAR+RV1": ("har", HAR_COLS + RV1_COLS),
    "HAR+RV1+TDA": ("har", HAR_COLS + RV1_COLS + config.TDA_FEATURES_HAR),
    "HAR+RVrob": ("har", HAR_COLS + RVROB_COLS),
    "HAR+RVrob+TDA": ("har", HAR_COLS + RVROB_COLS + config.TDA_FEATURES_HAR),
    "XGBoost": ("xgb", HAR_COLS),
    "XGBoost+TDA": ("xgb", HAR_COLS + config.TDA_FEATURES),
    "XGBoost+RV1": ("xgb", HAR_COLS + RV1_COLS),
    "XGBoost+RV1+TDA": ("xgb", HAR_COLS + RV1_COLS + config.TDA_FEATURES),
    "XGBoost+RVrob": ("xgb", HAR_COLS + RVROB_COLS),
    "XGBoost+RVrob+TDA": ("xgb", HAR_COLS + RVROB_COLS + config.TDA_FEATURES),
    "XGBoost+RVrob+TDA (no flag)": ("xgb", HAR_COLS + RVROB_COLS + TDA_NO_FLAG),
    "XGBoost+RVrob+TDA4": ("xgb", HAR_COLS + RVROB_COLS + config.TDA_FEATURES_HAR),
}
LADDER = [m for m in MODEL_SPECS if "no flag" not in m and "TDA4" not in m]
ALL_FEATURES = HAR_COLS + RVROB_COLS + config.TDA_FEATURES


def make_xgb() -> XGBRegressor:
    """XGBoost regressor with the fixed hyperparameters of Sec. 8.3."""
    return XGBRegressor(
        n_estimators=config.XGB_N_ESTIMATORS, max_depth=config.XGB_MAX_DEPTH,
        learning_rate=config.XGB_LEARNING_RATE, subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE, min_child_weight=config.XGB_MIN_CHILD_WEIGHT,
        reg_lambda=config.XGB_REG_LAMBDA, tree_method="hist", random_state=config.XGB_RANDOM_STATE,
        n_jobs=config.XGB_N_JOBS,
    )


def fit_predict(kind: str, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Fit HAR (OLS with intercept) or XGBoost on the training rows and predict log-RV."""
    if kind == "har":
        res = sm.OLS(y_train, sm.add_constant(X_train, has_constant="add")).fit()
        return res.predict(sm.add_constant(X_test, has_constant="add"))
    if kind == "xgb":
        model = make_xgb()
        model.fit(X_train, y_train)
        return model.predict(X_test).astype(float)
    raise ValueError(f"unknown model kind {kind!r}")


def usable_rows(df: pd.DataFrame) -> pd.Series:
    """Rows with the target and every feature of the full ladder observed (common sample for all models)."""
    return df[["y"] + ALL_FEATURES].notna().all(axis=1)


def walk_forward_folds(index: pd.DatetimeIndex, oos_start: str = config.OOS_START,
                       refit_days: int = config.REFIT_DAYS) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive [start, end) test windows of ``refit_days`` days from ``oos_start`` to the sample end."""
    start = pd.Timestamp(oos_start, tz="UTC")
    last = index.max()
    folds = []
    while start <= last:
        end = start + pd.Timedelta(days=refit_days)
        folds.append((start, end))
        start = end
    return folds


def purged_train_mask(index: pd.DatetimeIndex, test_start: pd.Timestamp) -> np.ndarray:
    """Training rows: grid times t whose forward label window (t, t+30min] ends by ``test_start``.

    Expanding window with purging of the last observations whose overlapping
    6-bar labels reach into the test window (Sec. 8.6).
    """
    horizon = pd.Timedelta(minutes=config.BAR_MINUTES * config.TARGET_BARS)
    return np.asarray(index + horizon <= test_start)


def walk_forward(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Out-of-sample log-RV forecasts of every model in ``models``.

    Expanding-window walk-forward from ``OOS_START``: refit every 30 days and
    forecast the next 30 days (Sec. 8.6). Returns a frame on the common usable
    OOS rows with ``y``, ``rv_target``, ``ret30`` and one column of predicted
    log-RV per model.
    """
    unknown = [m for m in models if m not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"unknown models {unknown}")
    data = df[usable_rows(df)]
    oos = data.index >= pd.Timestamp(config.OOS_START, tz="UTC")
    out = data.loc[oos, ["y", "rv_target", "ret30"]].copy()
    for m in models:
        out[m] = np.nan
    for test_start, test_end in walk_forward_folds(data.index):
        train = purged_train_mask(data.index, test_start)
        test = np.asarray((data.index >= test_start) & (data.index < test_end))
        if not test.any():
            continue
        y_train = data["y"].to_numpy()[train]
        t0 = time.time()
        for m in models:
            kind, cols = MODEL_SPECS[m]
            X = data[cols].to_numpy()
            out.loc[data.index[test], m] = fit_predict(kind, X[train], y_train, X[test])
        log.info("fold %s: train %d test %d (%.0fs)", test_start.date(), train.sum(), test.sum(), time.time() - t0)
    assert out[models].notna().all().all(), "every OOS row must have a forecast"
    return out


def training_importance(df: pd.DataFrame, model: str = "XGBoost+RVrob+TDA") -> pd.Series:
    """Normalized XGBoost feature importances (sklearn-wrapper default 'gain') on the training span before OOS (Sec. 9.5)."""
    kind, cols = MODEL_SPECS[model]
    if kind != "xgb":
        raise ValueError("importances are defined for XGBoost models only")
    data = df[usable_rows(df)]
    train = purged_train_mask(data.index, pd.Timestamp(config.OOS_START, tz="UTC"))
    xgb = make_xgb()
    xgb.fit(data[cols].to_numpy()[train], data["y"].to_numpy()[train])
    imp = pd.Series(xgb.feature_importances_, index=cols, name="importance")
    return (imp / imp.sum()).sort_values(ascending=False)
