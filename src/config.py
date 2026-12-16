"""Experiment parameters (module-level constants; see each comment for source)."""

import os
from pathlib import Path

# ---------------------------------------------------------------- data (Sec. 8.1)
ASSETS = ("BTC", "ETH")  # assets studied (Sec. 8.1)
TICKER_BTC = "X:BTCUSD"  # Massive crypto pair standing in for Binance US BTC/USDT (Sec. 8.1)
TICKER_ETH = "X:ETHUSD"  # Massive crypto pair standing in for Binance US ETH/USDT (Sec. 8.1)
SAMPLE_START = "2020-01-01"  # first day of the sample, inclusive (Sec. 8.1)
SAMPLE_END = "2023-12-31"  # last day of the sample, inclusive (Sec. 8.1)
WICK_REPAIR_THRESHOLD = 0.15  # wick beyond the candle body by more than 15% (of the body price) is clipped back (Sec. 8.1)
VARIANCE_FLOOR = 1e-8  # floor on five-minute variances before logs, variance units (Sec. 8.1)
FEATURE_CACHE_DIR = Path(os.environ.get("TDA_CACHE_DIR", "/tmp/tda_vol_cache")) / "features"  # on-disk cache outside the repository (not a paper parameter)

# ---------------------------------------------------------------- target (Sec. 8.2)
BAR_MINUTES = 5  # grid / bar length in minutes (Sec. 8.2)
TARGET_BARS = 6  # n five-minute bars in the forward 30-minute target window (Sec. 8.2)
YZ_ALPHA = 0.34  # Yang-Zhang weight constant in k = 0.34/(1.34 + (n+1)/(n-1)) (Sec. 8.2)

# ---------------------------------------------------------------- HAR lags (Sec. 8.3)
HAR_BARS_S = 1  # five-minute bars in the 5-minute backward window (Sec. 8.3)
HAR_BARS_M = 12  # five-minute bars in the 60-minute backward window (Sec. 8.3)
HAR_BARS_L = 96  # five-minute bars in the 480-minute backward window (Sec. 8.3)

# ---------------------------------------------------------------- one-minute controls (Sec. 8.5)
CONTROL_WINDOWS_MIN = (15, 60)  # trailing windows of one-minute data for RV1, BV, RR, minutes (Sec. 8.5)

# ---------------------------------------------------------------- topology (Sec. 8.4)
TDA_WINDOW_MIN = 60  # trailing window (t-60min, t] of one-minute returns (Sec. 8.4)
RETURN_CLIP = 0.20  # one-minute log-returns clipped at +/-20% (Sec. 8.4)
RETURN_SCALE = 100.0  # returns multiplied by 100 (percent units) (Sec. 8.4)
EMBED_DIM = 3  # Takens embedding dimension m (Sec. 8.4)
EMBED_DELAY = 1  # Takens delay tau (Sec. 8.4)
HOMOLOGY_COEFF = 2  # Z_2 coefficients (Sec. 8.4)
MIN_DISTINCT_RETURNS = 8  # windows with fewer distinct returns are degenerate (Sec. 8.4)
SIGNIFICANT_LOOP_THETA = 0.10  # persistence threshold for the significant-loop count (Sec. 8.4)
LANDSCAPE_LAYERS = 5  # persistence-landscape layers integrated in the L2 norm (Sec. 8.4)
LANDSCAPE_GRID_POINTS = 500  # uniform grid points over the diagram support; not specified in the paper (persim PersLandscapeApprox default num_steps)
WASSERSTEIN_P = 2  # order p of the Wasserstein change signal, l_inf ground metric (Sec. 6, Def. 6.2; Sec. 8.4)
TDA_N_JOBS = 4  # worker processes for window-level persistent homology (not a paper parameter)

TDA_FEATURES = [
    "w2_d1", "w2_d0", "winf_d1", "pe_d0", "pe_d1", "maxpers_d1",
    "totpers_d0", "totpers_d1", "nsig_d1", "land_d0", "land_d1", "degenerate",
]  # the twelve topological features (Sec. 8.4)
TDA_FEATURES_HAR = ["w2_d1", "pe_d1", "maxpers_d1", "nsig_d1"]  # four low-VIF features given to HAR (Sec. 8.4)

# ---------------------------------------------------------------- models (Sec. 8.3, 8.6)
XGB_N_ESTIMATORS = 300  # number of trees (Sec. 8.3)
XGB_MAX_DEPTH = 4  # maximum tree depth (Sec. 8.3)
XGB_LEARNING_RATE = 0.05  # learning rate (Sec. 8.3)
XGB_SUBSAMPLE = 0.8  # row subsampling (Sec. 8.3)
XGB_COLSAMPLE_BYTREE = 0.8  # column subsampling (Sec. 8.3)
XGB_MIN_CHILD_WEIGHT = 10  # minimum child weight (Sec. 8.3)
XGB_REG_LAMBDA = 1.0  # L2 regularization lambda (Sec. 8.3)
XGB_RANDOM_STATE = 0  # XGBoost seed; not specified in the paper
SENS_XGB_SEEDS = (0, 1, 2)  # XGBoost seeds of the seed-sensitivity check; the paper does not specify a seed
XGB_N_JOBS = 4  # XGBoost threads (not a paper parameter)
OOS_START = "2022-01-01"  # first out-of-sample day (Sec. 8.6)
REFIT_DAYS = 30  # refit every 30 days, predict the next 30 (Sec. 8.6)
DM_LAGS = TARGET_BARS - 1  # HAC truncation h-1 = 5 for overlapping 6-bar errors (Sec. 8.6)

# ---------------------------------------------------------------- regimes (Sec. 9.4)
TERRA_START = "2022-05-08 00:00"  # Terra/Luna window start, UTC, inclusive (Sec. 9.4; time of day not specified in the paper)
TERRA_END = "2022-05-15 00:00"  # Terra/Luna window end, UTC, inclusive (Sec. 9.4; time of day not specified in the paper)
FTX_START = "2022-11-07 00:00"  # FTX window start, UTC, inclusive (Sec. 9.4; time of day not specified in the paper)
FTX_END = "2022-11-16 00:00"  # FTX window end, UTC, inclusive (Sec. 9.4; time of day not specified in the paper)
SEC_BREAK = "2023-06-05 00:00"  # SEC action against Binance / Binance US (Sec. 9.4); time of day not specified in the paper
MAY2021_START = "2021-05-12"  # May 2021 sell-off band in Fig. 6, start; exact dates not specified in the paper
MAY2021_END = "2021-05-24"  # May 2021 sell-off band in Fig. 6, end; exact dates not specified in the paper

# ---------------------------------------------------------------- economic value (Sec. 9.6)
VAR_LEVELS = (0.01, 0.05)  # VaR coverage levels (Sec. 9.6)
VOL_TARGET_ANNUAL = 0.40  # annualized volatility target (Sec. 9.6)
PERIODS_PER_YEAR = 17_520  # non-overlapping 30-minute periods per year (Sec. 9.6)
LEVERAGE_CAP = 5.0  # maximum weight w_t (Sec. 9.6)
RISK_AVERSION = (2, 6, 10)  # quadratic-utility gamma values (Sec. 9.6)

# ---------------------------------------------------------------- outputs
# --- No-trade-minute sensitivity (slice check of the venue effect, Sec. 8.4) ---
NO_TRADE_SHARE_BTC = 0.37  # share of no-trade one-minute BTC/USDT bars on Binance US (Sec. 8.4)
NO_TRADE_SHARE_ETH = 0.55  # share of no-trade one-minute ETH/USDT bars on Binance US (Sec. 8.4)
SENS_START = "2021-01-01"  # first day of the sensitivity slice; not a paper parameter
SENS_END = "2022-06-30"  # last day of the sensitivity slice (out-of-sample 2022H1); not a paper parameter

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"  # aggregate tables and figures
VAR_SCALE_TO_30M = 6  # RV_hat_n is a per-five-minute-bar variance (Sec. 8.2); times n = 6 gives the 30-minute variance used in Sec. 9.6 (scaling not stated in the paper)
SENS_VAR_SCALES = (1, 6)  # variance-scale factors compared in the Sec. 9.6 sensitivity check: 1 = per-five-minute variance, 6 = 30-minute variance (scaling not stated in the paper)
