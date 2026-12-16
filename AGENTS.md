# AGENTS.md

This repository replicates Matt Koffman, *"Implementing Topological Data Analysis to Optimize Forecasting of
Short-Horizon Volatility in High Frequency Cryptocurrency Markets"*. It covers persistent-homology features
of Takens-embedded one-minute returns, 30-minute Yang–Zhang realized-variance targets, the HAR-RV / XGBoost
control ladder, HLN-corrected Diebold–Mariano tests, regime and break analyses, ablations, and VaR and
volatility-targeting exercises (Sec. 8–9).

## Layout

- `src/config.py`: every parameter, as module-level constants, each with its source.
- `src/volatility.py`: wick repair, Rogers–Satchell / Yang–Zhang target, HAR lags, one-minute controls (RV1, BV, RR).
- `src/topology.py`: Takens embedding, Ripser Z2 diagrams, the 12 TDA features (persim Wasserstein, landscapes).
- `src/dataset.py`: builds the aligned 5-minute dataset for one asset (target, HAR lags, controls, TDA).
- `src/models.py`, `src/pipeline.py`: HAR-RV OLS and XGBoost, plus the expanding-window, purged walk-forward.
- `src/evaluation.py`: QLIKE, MSE-log, the HLN-corrected DM test, VaR coverage, volatility targeting and CE.
- `data/data_loader.py`: the only market-data path (QuantX Dataloader, `X:BTCUSD` / `X:ETHUSD` 1-minute bars).
- `exp/`: one script per experiment plus the sensitivity checks `sens_no_trade_minutes.py`, `sens_xgb_seed.py` and `sens_var_scale.py`. Each writes aggregate CSVs and PNGs to `results/`.
- `tests/`: pytest unit tests on synthetic inputs, plus `market_data`-marked tests on a small cached slice.
- `results/RESULTS.md`: comparison with the paper, verdicts, deviations, and the items not reproduced.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env                    # DATALOADER_API_KEY, MASSIVE_API_KEY
python -m pytest -m "not market_data"   # unit tests only
python -m pytest                        # all tests (needs the keys)
python -m exp.exp1_insample_correlations
python -m exp.exp2_forecast_ladder
python -m exp.exp3_regimes
python -m exp.exp4_importance_ablations
python -m exp.exp5_economic_value
python -m exp.sens_no_trade_minutes [--full-sample]
python -m exp.sens_xgb_seed
python -m exp.sens_var_scale
./reproduce.sh                          # tests plus every experiment
```

The experiments already run the paper's full configuration: the 2020–2023 sample, out-of-sample 2022–2023,
and both assets.

## Conventions

- Parameters live only in `src/config.py`. Market data is loaded only through `data/data_loader.py`.
- Bars and feature caches go to `/tmp/tda_vol_cache` (override with `TDA_CACHE_DIR`), never into the repository.
- `results/` holds only aggregate tables and static PNG figures; it never holds date-indexed series or HTML.
- API keys live only in an uncommitted `.env`.
- A rerun of an experiment overwrites its files in `results/`. The numbers and verdicts in
  `results/RESULTS.md` must then be checked against the new files and updated by hand.
