# Implementing Topological Data Analysis to Optimize Forecasting of Short-Horizon Volatility in High Frequency Cryptocurrency Markets

Replication of Matt Koffman, *"Implementing Topological Data Analysis to Optimize Forecasting of
Short-Horizon Volatility in High Frequency Cryptocurrency Markets"*. The paper links no code or data.

The paper builds persistent-homology features from Takens embeddings (m = 3, tau = 1) of trailing
60-minute windows of one-minute BTC and ETH log-returns. It then tests whether these features improve
30-minute-ahead Yang–Zhang realized-variance forecasts from HAR-RV and XGBoost once finer-frequency
information (one-minute RV, bipower variation, realized range) is controlled for.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

One-minute bars are loaded through the QuantX Dataloader (`data/data_loader.py`) and cached under `/tmp`.

## Experiments

| Command | Content |
|---|---|
| `python -m exp.exp1_insample_correlations` | In-sample co-movement of W2(D1) with forward log-RV and the frequency confound (Sec. 9.1, Fig. 6) |
| `python -m exp.exp2_forecast_ladder` | Out-of-sample HAR-RV / XGBoost control ladder with HLN-corrected DM tests (Sec. 9.2–9.3) |
| `python -m exp.exp3_regimes` | Terra/Luna and FTX crash windows, cumulative QLIKE gain, June 2023 SEC break (Sec. 9.4) |
| `python -m exp.exp4_importance_ablations` | Feature importances and the degeneracy-flag / four-feature ablations (Sec. 9.5) |
| `python -m exp.exp5_economic_value` | VaR coverage, volatility targeting and certainty-equivalent gains (Sec. 9.6) |
| `python -m exp.sens_no_trade_minutes` | Sensitivity check on a 2021-01 to 2022-06 slice: TDA gains with and without the venue no-trade share of Sec. 8.4 (about 15 min); `--full-sample` repeats the no-trade case over 2020–2023 (about 50 min) |
| `python -m exp.sens_xgb_seed` | Sensitivity check: controlled XGBoost topological gain under XGBoost seeds 0, 1, 2 over 2022–2023 (about 10 min) |
| `python -m exp.sens_var_scale` | Sensitivity check: VaR and volatility targeting with the forecast on the five-minute and the 30-minute variance scale (seconds, from cached forecasts) |

`./reproduce.sh` runs the tests and all experiments in order. Results go to `results/`, and the
comparison with the paper is in `results/RESULTS.md`.

## Tests

```bash
python -m pytest -m "not market_data"   # unit tests on synthetic inputs
python -m pytest                        # also the market-data tests (need the API keys)
```
