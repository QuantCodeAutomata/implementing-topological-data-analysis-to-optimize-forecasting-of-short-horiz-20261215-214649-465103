# Results: Implementing Topological Data Analysis to Optimize Forecasting of Short-Horizon Volatility in High Frequency Cryptocurrency Markets

Replication of Matt Koffman, *"Implementing Topological Data Analysis to Optimize Forecasting of
Short-Horizon Volatility in High Frequency Cryptocurrency Markets"*.

**Data used.** One-minute bars of the Massive crypto pairs `X:BTCUSD` and `X:ETHUSD`, loaded through
the QuantX Dataloader (`data_source = massive` for every request, no Yahoo backstop involved).
The sample is 2020-01-01 to 2023-12-31, with out-of-sample evaluation from 2022-01-01 to 2023-12-31
(`exp2_oos_sample.csv`: 210,235 BTC and 210,229 ETH five-minute observations; paper 209,910 and 209,999).
The executed configuration is the paper's full configuration: the full sample, both assets, all
model configurations, and the walk-forward protocol of Sec. 8.6 (expanding window, refit every 30 days,
purged labels). Nothing was reduced for runtime.

**Verdict rule.** A metric is *reproduced* if it lies within 10% of the paper's value with the same
sign and the paper's qualitative statement holds. It is *not reproduced* if it differs by more than
50%, has the opposite sign, or the qualitative statement fails. Anything in between is *partially
reproduced*.

**Main finding.** The construction of the topological signal reproduces (Experiment 1). The
forecast gains that the paper attributes to topology are much smaller on this data (Experiments 2–5).
TDA still lowers QLIKE significantly in the HAR-RV models (DM 5.7–10.9), but the XGBoost gains
are not significant. The data differ from the paper's venue in the property the paper names as a
risk for its result: no-trade minutes. The paper reports 37% (BTC) and 55% (ETH) no-trade
one-minute bars on Binance US, and our aggregated feed has essentially none (see "Deviations from the paper").

## In-Sample Topological Signal Co-Movement and Frequency-Confound Correlation Analysis (2020–2023)

Command: `python -m exp.exp1_insample_correlations`. Files: `exp1_correlations.csv`,
`exp1_stress_spikes.csv`, `exp1_btc_w2_vs_vol.png` (Sec. 9.1, Fig. 6, Sec. 8.5).

| Asset | Metric | Ours | Paper | Verdict |
|---|---|---|---|---|
| BTC | corr(W2(D1(t), D1(t-1)), forward 30-min log-RV) | 0.6106 | ≈ 0.60 | reproduced |
| BTC | corr(degree-0 total persistence, trailing 60-min log 1-min RV) | 0.7890 | 0.83 | reproduced |
| ETH | corr(degree-0 total persistence, trailing 60-min log 1-min RV) | 0.8039 | 0.70 | partially reproduced |
| ETH | corr(W2(D1), forward 30-min log-RV) | 0.6373 | not reported | – |

There are no degenerate windows in this data, so the "all windows" and "non-degenerate" rows of
`exp1_correlations.csv` are identical.

Stress spikes (`exp1_stress_spikes.csv`): in each episode, the mean of W2(D1) is a multiple of its
full-sample median.

| Episode | BTC | ETH |
|---|---|---|
| May 2021 sell-off | 3.78× | 3.98× |
| Terra/Luna | 3.00× | 2.75× |
| FTX | 1.96× | 2.09× |
| Full sample | 1.32× | 1.29× |

The signal spikes in all three stress episodes, as Fig. 6 shows (reproduced qualitatively). The
frequency confound is present on both assets.

## Out-of-Sample Volatility Forecasting and Frequency-Confound Control Ladder (HAR-RV & XGBoost)

Command: `python -m exp.exp2_forecast_ladder`. Files: `exp2_losses.csv`, `exp2_dm_tests.csv`,
`exp2_qlike_ladder.png` (Sec. 9.2–9.3, Table 2, Fig. 7, Table 3).

### Loss levels

| Asset | Model | QLIKE ours | QLIKE paper | MSE-log ours | MSE-log paper | Verdict (QLIKE / MSE-log) |
|---|---|---|---|---|---|---|
| BTC | HAR-RV | 0.3202 | 0.6388 | 0.3910 | 0.7250 | partially / partially |
| BTC | HAR+TDA | 0.3172 | 0.6000 | 0.3903 | 0.7298 | partially / partially |
| BTC | HAR+RV1 | 0.3234 | 0.6483 | 0.3885 | 0.7218 | not / partially |
| BTC | HAR+RV1+TDA | 0.3204 | 0.6116 | 0.3878 | 0.7214 | partially / partially |
| BTC | XGBoost | 0.3173 | 0.653 (Fig. 7) | 0.3855 | – | not / – |
| BTC | XGBoost+RVrob | 0.3169 | 0.604 (Fig. 7) | 0.3657 | – | partially / – |
| BTC | XGBoost+RVrob+TDA | 0.3170 | 0.585 (Fig. 7) | 0.3640 | – | partially / – |
| ETH | HAR-RV | 0.3591 | 1.0350 | 0.4257 | 1.1065 | not / not |
| ETH | HAR+TDA | 0.3559 | 0.9608 | 0.4246 | 1.1127 | not / not |
| ETH | HAR+RV1 | 0.3646 | 1.0292 | 0.4201 | 1.1082 | not / not |
| ETH | HAR+RV1+TDA | 0.3612 | 0.9599 | 0.4192 | 1.1111 | not / not |
| ETH | XGBoost | 0.3554 | 1.073 (Fig. 7) | 0.4156 | – | not / – |
| ETH | XGBoost+RVrob | 0.3575 | 0.966 (Fig. 7) | 0.3937 | – | not / – |
| ETH | XGBoost+RVrob+TDA | 0.3567 | 0.909 (Fig. 7) | 0.3917 | – | not / – |

All loss levels are about one half (BTC) to one third (ETH) of the paper's. The forecast target is
much less noisy on this data than on the paper's venue (see "Deviations from the paper").

### QLIKE reductions and HLN-corrected Diebold–Mariano statistics (positive = alternative better)

| Asset | Comparison | QLIKE red. ours | paper | DM ours | DM paper | MSE-log red. ours | Verdict |
|---|---|---|---|---|---|---|---|
| BTC | HAR-RV → HAR+TDA | 0.91% | 6.1% | 7.76 | – | 0.17% | not reproduced |
| BTC | HAR-RV → HAR+RV1 | −1.02% | worse | −3.08 | – | 0.64% | reproduced (sign) |
| BTC | HAR+RVrob → HAR+RVrob+TDA | 0.78% | 3.30% | 5.66 | 9.85 | 0.22% | not reproduced (red.); partially (DM) |
| BTC | XGBoost → XGBoost+TDA | −0.06% | 6.9% | −0.28 | – | 1.03% | not reproduced |
| BTC | XGBoost → XGBoost+RVrob | 0.11% | 7.4% | 0.20 | – | 5.13% | not reproduced |
| BTC | XGBoost+RVrob → XGBoost+RVrob+TDA | −0.04% | 3.25% | −0.21 | 8.94 | 0.48% | not reproduced |
| ETH | HAR-RV → HAR+TDA | 0.90% | 7.2% | 6.05 | – | 0.26% | not reproduced |
| ETH | HAR+RVrob → HAR+RVrob+TDA | 0.68% | 3.9% | 6.84 | 7.57 | 0.24% | not reproduced (red.); reproduced (DM) |
| ETH | XGBoost → XGBoost+TDA | 0.03% | 14.1% | 0.10 | – | 1.37% | not reproduced |
| ETH | XGBoost → XGBoost+RVrob | −0.59% | 10.0% | −1.06 | – | 5.28% | not reproduced |
| ETH | XGBoost+RVrob → XGBoost+RVrob+TDA | 0.20% | 5.9% | 0.89 | 7.84 | 0.51% | not reproduced |

The remaining ladder steps are in `exp2_dm_tests.csv`. Two qualitative results hold:

- Plain RV1 controls do not reproduce the naive TDA gain. They worsen HAR QLIKE on both assets
  (−1.02% BTC, −1.53% ETH).
- In the HAR models, adding TDA on top of RVrob gives significant QLIKE reductions (p < 2e-8 on both assets).

Two do not hold:

- The size of every QLIKE gain, which is about 1% or less here against 3–14% in the paper.
- The significance of the XGBoost TDA gains.

The paper says gains concentrate in QLIKE rather than MSE-log. That is not reproduced either: on this
data, TDA lowers MSE-log in every model (DM 1.95–12.47), while the XGBoost QLIKE effects are not significant.

## Turbulent Regime Evaluation and Structural Break Analysis (Terra/Luna, FTX, and June 2023 SEC Liquidity Shock)

Command: `python -m exp.exp3_regimes`. Files: `exp3_regime_qlike.csv`, `exp3_cumulative_gain.csv`,
`exp3_cumulative_qlike_gain.png`, `exp3_sec_break.csv` (Sec. 9.4, Table 4).

### Regime QLIKE (XGBoost+RVrob → XGBoost+RVrob+TDA)

| Asset | Regime | n | Ours | Paper | Verdict |
|---|---|---|---|---|---|
| BTC | Terra/Luna | 2017 | 0.1549 → 0.1550 | 0.5025 → 0.4765 | not reproduced |
| BTC | FTX | 2593 | 0.2897 → 0.2893 | 0.5477 → 0.5446 | partially reproduced (levels −47%, direction holds) |
| ETH | Terra/Luna | 2017 | 0.1459 → 0.1466 | 0.5492 → 0.5250 | not reproduced |
| ETH | FTX | 2593 | 0.2331 → 0.2326 | 1.2199 → 1.1846 | not reproduced |

The window sizes match the paper's (n ≈ 2,017 and 2,593).

- The paper finds XGBoost+RVrob+TDA lowest in all four cells. Here it is lowest only in the ETH FTX
  cell (`lowest_in_cell` column): not reproduced.
- The paper finds that HAR+RVrob+TDA degrades during FTX. That holds for BTC (0.2864 → 0.2899) but
  not for ETH (0.2371 → 0.2370; paper 1.2816 → 1.3127): partially reproduced.

### Cumulative QLIKE gain and the SEC break

**Cumulative gain.** The sum over the out-of-sample period of
l(XGBoost+RVrob) − l(XGBoost+RVrob+TDA) ends at −27.4 for BTC and 153.3 for ETH. The paper reports
≈ 4,100 and ≈ 11,800: not reproduced.

| Asset | Period | QLIKE red. ours | paper | DM ours | DM paper | Verdict |
|---|---|---|---|---|---|---|
| BTC | pre 2023-06-05 | 0.12% | 3.9% | 0.63 | 8.5 | not reproduced |
| BTC | post 2023-06-05 | −0.46% | 1.0% | −0.92 | 3.1 | not reproduced |
| ETH | pre 2023-06-05 | −0.05% | 7.5% | −0.21 | 7.3 | not reproduced |
| ETH | post 2023-06-05 | 0.69% | 2.1% | 1.37 | 3.1 | not reproduced |

Liquidity diagnostics, our data against the paper:

| Diagnostic | Ours | Paper |
|---|---|---|
| Median daily volume, post vs pre | −44.8% BTC, −63.4% ETH | −82%, −90% |
| Flat one-minute ETH bars, pre → post | 0.00% → 0.01% | 44% → 70% |
| Degenerate windows | 0.00% | 0.15% → 2.6% |

The SEC break does not produce the paper's liquidity collapse in this aggregated multi-venue feed.

## Feature Importance Analysis and Specification Ablations (Degeneracy Flag & Four-Feature Parity)

Command: `python -m exp.exp4_importance_ablations`. Files: `exp4_feature_importance.csv`,
`exp4_feature_importance.png`, `exp4_ablations.csv` (Sec. 9.5).

**Importance** (XGBoost gain, normalized; fit on 2020–2021):

| Asset | Statement | Ours | Paper | Verdict |
|---|---|---|---|---|
| BTC | degree-0 total persistence | 0.0233, rank 7 | 0.095 | not reproduced |
| BTC | degree-1 total persistence | 0.0067, rank 9 | 0.069 | not reproduced |
| BTC | total persistence ranks directly behind the volatility controls | degree-0 TP ranks 7th, right after the six HAR/control inputs ranked 1–6; degree-1 TP is 9th | yes | partially reproduced |
| ETH | degree-0 persistence entropy | 0.0022, rank 14 | 0.188, rank 2 | not reproduced |

On ETH the top topological feature is degree-0 total persistence (rank 6).

**Ablations** (DM: HLN-corrected, h − 1 = 5):

| Asset | Comparison | QLIKE red. ours | paper | DM ours | paper | Verdict |
|---|---|---|---|---|---|---|
| BTC | XGB+RVrob → XGB+RVrob+TDA (no flag) | 0.09% | ≈ unchanged vs full | 0.45 | 8.74 | not reproduced |
| BTC | no flag vs with flag | −0.13% | ≈ 0 | p = 0.152 | p = 0.63 | reproduced (insignificant) |
| BTC | XGB+RVrob → XGB+RVrob+TDA4 | 0.33% | 2.2% | 2.25 | 7.91 | not reproduced |
| ETH | XGB+RVrob → XGB+RVrob+TDA (no flag) | 0.31% | ≈ unchanged vs full | 1.17 | 7.59 | not reproduced |
| ETH | no flag vs with flag | −0.11% | ≈ 0 | p = 0.474 | p = 0.59 | reproduced (insignificant) |
| ETH | XGB+RVrob → XGB+RVrob+TDA4 | 0.14% | 3.1% | 0.79 | 7.54 | not reproduced |

**Qualitative result.** The paper finds the XGBoost-TDA4 gain smaller than the HAR+RVrob+TDA gain.
That holds here: 0.33% < 0.78% (BTC) and 0.14% < 0.68% (ETH), so it is reproduced as a ranking.
The degeneracy flag never fires on this data, so its ablation is trivially null.

## Economic Significance: Value-at-Risk Coverage and Volatility-Targeting Strategy Backtest

Command: `python -m exp.exp5_economic_value`. Files: `exp5_var_coverage.csv`,
`exp5_vol_targeting.csv`, `exp5_ce_gains.csv` (Sec. 9.6).

The tests use non-overlapping 30-minute periods: 35,040 for BTC and 35,039 for ETH.

### VaR violation rates (%)

| Asset | Level | XGB+RVrob ours | paper | XGB+RVrob+TDA ours | paper | Verdict |
|---|---|---|---|---|---|---|
| BTC | 1% | 1.16 | 3.56 | 1.16 | 3.50 | not reproduced |
| BTC | 5% | 2.75 | 7.37 | 2.73 | 7.22 | not reproduced |
| ETH | 1% | 1.40 | 6.45 | 1.43 | 6.11 | not reproduced |
| ETH | 5% | 3.20 | 11.60 | 3.21 | 11.22 | not reproduced |

- The paper finds TDA closest to nominal in every case. Here it is closer in only one of four cases
  (ETH 5%); BTC 1% is a tie: not reproduced.
- Our forecasts are much better calibrated than the paper's. Its 3.5–6.5% violation rates at the 1%
  level reflect variance understatement on its venue (Sec. 9.6).

### Volatility targeting (40% target, 5× cap) and certainty-equivalent gains

| Asset | Model | Realized vol ours | paper | Verdict |
|---|---|---|---|---|
| BTC | XGB+RVrob | 34.99% | 56.8% | partially reproduced |
| BTC | XGB+RVrob+TDA | 34.91% | 56.1% | partially reproduced |
| ETH | XGB+RVrob | 37.14% | 76.0% | not reproduced |
| ETH | XGB+RVrob+TDA | 37.12% | 73.4% | partially reproduced |

The paper finds that TDA tracks the 40% target more closely. Here the TDA strategy is marginally
farther from the target on both assets: not reproduced. All models undershoot the target here and
overshoot it in the paper.

| Asset | γ | CE gain ours (% p.a.) | paper | Verdict |
|---|---|---|---|---|
| BTC | 2 / 6 / 10 | 1.03 / 1.13 / 1.24 | 6 to 9 | not reproduced |
| ETH | 2 / 6 / 10 | −0.21 / −0.19 / −0.16 | 17 to 32 | not reproduced |

## Sensitivity check: venue no-trade minutes

Sec. 8.4 reports that 37% of BTC/USDT and 55% of ETH/USDT one-minute bars on Binance US are
no-trade bars (O = H = L = C), whereas the aggregated feed used here has essentially none. This check
(`python -m exp.sens_no_trade_minutes`, `results/sens_no_trade_minutes.csv`) rebuilds the dataset on
the slice 2021-01-01 to 2022-06-30 (out-of-sample 2022-01-01 to 2022-06-30, 52,123 five-minute
observations), once unchanged and once after turning the lowest-volume 37% (BTC) or 55% (ETH) of each
day's minutes into no-trade bars at the previous close. Everything else (target, controls, TDA
features, walk-forward protocol, DM test) is identical. It is a check on a slice, not a reproduction
of a paper table.

QLIKE reduction from adding the TDA features (%, HLN-corrected DM in parentheses):

| Asset | No-trade share (flat / degenerate) | HAR → HAR+TDA | HAR+RVrob → +TDA | XGBoost → XGBoost+TDA | XGBoost+RVrob → +TDA | QLIKE HAR-RV |
|---|---|---|---|---|---|---|
| BTC | 0 (0.00% / 0.00%) | 0.19 (1.00) | 0.20 (1.59) | −0.83 (−2.07) | −0.19 (−0.80) | 0.299 |
| BTC | 0.37 (36.9% / 0.32%) | 1.90 (3.72) | 3.06 (2.37) | −1.45 (−1.09) | 0.81 (1.08) | 0.441 |
| ETH | 0 (0.00% / 0.00%) | 0.15 (1.55) | 0.05 (0.88) | −1.11 (−3.29) | −0.22 (−1.06) | 0.239 |
| ETH | 0.55 (55.0% / 5.15%) | 2.05 (3.55) | 1.12 (1.63) | −0.97 (−1.95) | 1.66 (1.80) | 0.709 |

With no-trade minutes the QLIKE levels rise toward the paper's (paper full-period HAR-RV 0.639 BTC,
1.035 ETH), the HAR TDA gains grow by a factor of 10 to 20 and become significant in the naive
comparison, and the controlled XGBoost gain turns from negative to positive, though it stays
insignificant on this half-year slice; the naive XGBoost gain stays negative. Flattening is an
approximation of a thin venue (the minutes are
chosen by volume, not by the venue's actual trading), so it shows the direction of the effect, not
the paper's magnitude: part of the paper's topological gain is consistent with a liquidity
(no-trade-minute) effect that the aggregated feed does not have.

The same no-trade construction was then applied to the whole 2020–2023 sample, with out-of-sample
2022–2023 as in Experiment 2 (`python -m exp.sens_no_trade_minutes --full-sample`,
`results/sens_no_trade_minutes_full.csv`). Its QLIKE reductions (%, HLN-corrected DM in parentheses)
are shown next to the unchanged Experiment 2 values (`results/exp2_dm_tests.csv`) and the paper's:

| Asset | Comparison | Unchanged feed | With no-trade minutes | Paper |
|---|---|---|---|---|
| BTC | HAR-RV → HAR+TDA | 0.91 (7.76) | 1.78 (3.47) | 6.1 |
| BTC | HAR+RVrob → HAR+RVrob+TDA | 0.78 (5.66) | 1.22 (3.79) | 3.30 (9.85) |
| BTC | XGBoost → XGBoost+TDA | −0.06 (−0.28) | 0.51 (1.40) | 6.9 |
| BTC | XGBoost+RVrob → XGBoost+RVrob+TDA | −0.04 (−0.21) | 0.88 (2.63) | 3.25 (8.94) |
| ETH | HAR-RV → HAR+TDA | 0.90 (6.05) | 1.66 (7.28) | 7.2 |
| ETH | HAR+RVrob → HAR+RVrob+TDA | 0.68 (6.84) | 0.94 (3.34) | 3.9 (7.57) |
| ETH | XGBoost → XGBoost+TDA | 0.03 (0.10) | −0.91 (−3.25) | 14.1 |
| ETH | XGBoost+RVrob → XGBoost+RVrob+TDA | 0.20 (0.89) | 0.01 (0.03) | 5.9 (7.84) |

Over the full out-of-sample period, the no-trade minutes raise HAR-RV QLIKE to 0.460 (BTC) and 0.757
(ETH), against the paper's 0.639 and 1.035. Every BTC gain moves toward the paper's value, and the
controlled XGBoost gain becomes significant (DM 2.63). For ETH, only the linear gains move toward the
paper; the XGBoost gains do not. All gains stay well below the paper's values. The venue's no-trade
minutes therefore explain only part of the gap, and the cause of the rest was not identified.

## Sensitivity check: XGBoost seed

The paper does not state the XGBoost seed. `python -m exp.sens_xgb_seed` (`results/sens_xgb_seed.csv`)
reruns the full 2022–2023 walk-forward of XGBoost+RVrob and XGBoost+RVrob+TDA with seeds 0, 1 and 2:

| Asset | Seed | QLIKE XGBoost+RVrob | QLIKE XGBoost+RVrob+TDA | Reduction (%) | DM (HLN) |
|---|---|---|---|---|---|
| BTC | 0 | 0.3169 | 0.3170 | −0.04 | −0.21 |
| BTC | 1 | 0.3165 | 0.3167 | −0.06 | −0.25 |
| BTC | 2 | 0.3166 | 0.3165 | 0.04 | 0.16 |
| ETH | 0 | 0.3575 | 0.3567 | 0.20 | 0.89 |
| ETH | 1 | 0.3576 | 0.3564 | 0.34 | 1.09 |
| ETH | 2 | 0.3573 | 0.3575 | −0.08 | −0.43 |

Under every seed the controlled XGBoost topological gain stays within ±0.35% and is never significant,
against the paper's 3.25% (BTC) and 5.9% (ETH). The seed therefore does not explain the gap.

## Sensitivity check: variance scale in the VaR and volatility-targeting exercises

The paper does not state how the per-five-minute-bar forecast RV_hat_n (Sec. 8.2) is put on the
30-minute scale of Sec. 9.6. `python -m exp.sens_var_scale` (`results/sens_var_scale.csv`) repeats the
Sec. 9.6 exercises with the forecast used as is (factor 1) and multiplied by 6 (factor 6, the main
configuration):

| Asset | Model | Factor | VaR 1% violations | VaR 5% violations | Realized vol (40% target) |
|---|---|---|---|---|---|
| BTC | XGB+RVrob | 1 | 8.31% | 14.34% | 85.59% |
| BTC | XGB+RVrob+TDA | 1 | 8.31% | 14.34% | 85.41% |
| BTC | XGB+RVrob | 6 | 1.16% | 2.75% | 34.99% |
| BTC | XGB+RVrob+TDA | 6 | 1.16% | 2.73% | 34.91% |
| ETH | XGB+RVrob | 1 | 9.66% | 16.04% | 90.93% |
| ETH | XGB+RVrob+TDA | 1 | 9.66% | 16.06% | 90.90% |
| ETH | XGB+RVrob | 6 | 1.40% | 3.20% | 37.14% |
| ETH | XGB+RVrob+TDA | 6 | 1.43% | 3.21% | 37.12% |

The paper's violation rates (3.5–6.5% at 1%, 7.2–11.6% at 5%) and realized volatilities (56–76%) lie
between the two factors. On this feed the mean squared 30-minute return is 0.539 (BTC) and 0.616 (ETH)
times the mean 30-minute target variance, so the range-based target overstates close-to-close
variance here, whereas the paper reports that it understates it on its venue (Sec. 9.6). The scale
shifts the levels of both models together and does not change the comparison between them. Neither
convention reproduces the paper's levels; the level gap is consistent with the difference in the
price feed, but no run isolates that cause.

## Deviations from the paper

- **Data source and venue.** The paper uses Binance US BTC/USDT and ETH/USDT one-minute bars
  (Sec. 8.1). Massive serves no USDT pairs: requests for `X:BTCUSDT` and `X:ETHUSDT` return an empty
  dataset. We use the aggregated `X:BTCUSD` and `X:ETHUSD` one-minute bars instead.
  - Binance US prints appear in Massive's `X:BTCUSD`/`X:ETHUSD` trade records in 2020–early 2021.
    They are absent from September 2021 through the end of the sample. Venue-specific bars therefore
    cannot be rebuilt for the out-of-sample period.
  - The aggregated feed is far more liquid than the paper's venue:
    - flat one-minute bars are essentially absent (`exp3_sec_break.csv`: 0.00% for both assets;
      paper 37% BTC and 55% ETH no-trade bars, 44% → 70% for ETH around the SEC break);
    - no window is degenerate (paper 0.8% BTC, 6.8% ETH);
    - median daily volume falls only 45–63% after 2023-06-05 (paper 82–90%).
  - The paper itself notes, in its discussion of the data, that cleaner data could shrink the topological gain if part
    of the signal is a liquidity artifact.
  - Consistent with a less noisy target, all our loss levels are one third to one half of the paper's.
  - **Cause of the gap only partly isolated.** The paper's venue data cannot be obtained for
    2022–2023, so no run uses it. The sensitivity check above imposes the paper's no-trade share,
    on a slice and over the full sample. It moves loss levels, linear TDA gains and the BTC XGBoost
    gains toward the paper's values, but they stay well below the paper's magnitudes, so the full cause of the gap in Experiments 2–5 is not
    identified. The in-sample signal properties (Experiment 1) do
    reproduce on this data.
- **Wick repair (Sec. 8.1).** The paper does not give the exact rule for a wick that "exceeds the body
  by more than 15%". We implement it relative to price: H > 1.15·max(O, C) is set to max(O, C), and
  L < 0.85·min(O, C) to min(O, C). It alters 2 BTC and 20 ETH bars (paper: 5 and 13).
- **Five-minute HAR lag (Sec. 8.3).** The Yang–Zhang weight is undefined for n = 1. The five-minute
  lag uses the Rogers–Satchell term of the bar, which is the k → 0 limit. The 60- and 480-minute lags
  use the estimator of Sec. 8.2 with n = 12 and 96 five-minute bars.
- **One-minute controls.** The paper does not state their scale. They enter the models as logs,
  floored at the target floor of 10⁻⁸.
- **Wasserstein distances (Def. 6.2).** W2 is computed by optimal matching with the l∞ ground metric
  and diagonal projection, implemented with the Hungarian algorithm. W∞ is the bottleneck distance
  (`persim.bottleneck`).
- **Unspecified TDA details.** The paper does not specify:
  - the persistence-entropy log base (natural log used);
  - the landscape grid size (a uniform grid over the diagram support, first 5 layers);
  - the value for an empty degree-1 diagram (0).
- **Purging (Sec. 8.6).** Training observations whose 30-minute label window extends past the start
  of the test block are dropped (5 observations per fold).
- **Thirty-minute variance in Sec. 9.6.** RV_hat is a per-five-minute-bar variance (Sec. 8.2). For VaR
  and volatility targeting it is multiplied by 6 to give a 30-minute variance. The paper does not state
  this scaling; the variance-scale sensitivity check reports the unscaled alternative.
- **Unspecified constants.** The XGBoost seed (0) is not specified in the paper; seeds 1 and 2 give the same conclusions (see the seed sensitivity check). The feature-importance
  type is XGBoost's default (gain).
- **Sample sizes.** The paper's out-of-sample sample has 209,910 BTC and 209,999 ETH observations;
  ours has 210,235 and 210,229, because our feed has almost no missing minutes.

## Not reproduced

- **Size of the topological forecast gains** (Sec. 9.2–9.3, Table 3): the naive 6–14% and controlled
  3–6% QLIKE reductions, and the significance of the XGBoost TDA gains.
- **Regime and break results** (Table 4, the cumulative gain and the SEC-break split of Sec. 9.4).
- **Ablation DM statistics** (Sec. 9.5).
- **Economic-value results** (Sec. 9.6): VaR coverage, volatility-target tracking and
  certainty-equivalent gains.

All of these depend on Binance US one-minute bars for 2022–2023. That venue's data is not available
from the data source used here, and on the aggregated feed the effects are small or absent (see the
tables above).
