#!/usr/bin/env bash
# Runs the test suite and every experiment from the repository root.
set -e
python -m pytest
python -m exp.exp1_insample_correlations
python -m exp.exp2_forecast_ladder
python -m exp.exp3_regimes
python -m exp.exp4_importance_ablations
python -m exp.exp5_economic_value
python -m exp.sens_no_trade_minutes
python -m exp.sens_no_trade_minutes --full-sample
python -m exp.sens_xgb_seed
python -m exp.sens_var_scale
