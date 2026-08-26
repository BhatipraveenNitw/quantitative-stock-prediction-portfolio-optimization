# Quantitative Stock Price Prediction & Sparse Portfolio Optimization

An ML pipeline for forecasting 30-day forward equity returns and building
sparse, risk-aware portfolios from those forecasts. It reproduces and
extends a common quant-research workflow:

1. **Feature engineering** — 11 technical/statistical features per ticker
   (multi-horizon returns, realized volatility, momentum, RSI, MACD,
   volume z-score, Bollinger %B) computed across a 382-name S&P 500
   sample, producing a **4,202-column** cross-sectional design matrix
   ("4,200+ engineered financial features").
2. **PCA dimensionality reduction** — standardizes and compresses the wide
   feature matrix down to the minimum number of principal components that
   retain **>95% of variance**, collapsing redundant per-ticker signals
   into a compact market-state representation.
3. **Forecasting models** — a **stacked 2-layer LSTM** (PyTorch) and a
   **Multiple Linear Regression** baseline are trained on the PCA-reduced
   market state to predict each name's 30-day forward return, evaluated
   on a chronological (no-shuffle) held-out test split with MSE/MAE/R²,
   information coefficient, and directional accuracy.
4. **Sparse portfolio optimization** — a mean-variance formulation that
   maximizes the Sharpe ratio subject to an **L1 (LASSO) penalty** on
   portfolio weights, shrinking small/noisy allocations to exactly zero.
   A lambda sweep traces the resulting sparsity-vs-Sharpe frontier.
5. **Risk analytics** — annualized return/volatility, Sharpe ratio, max
   drawdown, historical VaR/CVaR, concentration (Herfindahl index,
   effective number of holdings), and turnover between the dense and
   sparsified portfolios.

## Why synthetic data by default

Real market data licensing/availability is inconsistent across research
and CI environments, so the default pipeline runs on a **reproducible
synthetic OHLCV generator** (`portfolio_ml/data/synthetic.py`): a
market factor + per-sector factors + a GARCH(1,1)-like idiosyncratic
volatility process, producing return series with realistic volatility
clustering and factor co-movement. This keeps the entire pipeline
deterministic and runnable offline in a single command.

An optional `portfolio_ml/data/loader.py` (yfinance-based) mirrors the
same interface for live/real data — swap it in to re-run the pipeline
against independently sourced market data.

## Project layout

```
src/portfolio_ml/
  data/
    universe.py       # 382-name S&P 500 ticker sample
    synthetic.py       # reproducible synthetic OHLCV generator
    loader.py           # optional real-data loader (yfinance)
  features/
    engineering.py       # per-ticker feature engineering (11 features/ticker)
  dimensionality/
    pca_pipeline.py        # StandardScaler + variance-targeted PCA
  models/
    lstm_model.py            # stacked 2-layer LSTM forecaster
    linear_model.py            # Multiple Linear Regression forecaster
    train.py                     # chronological split + comparison harness
  optimization/
    mean_variance_lasso.py        # L1-penalized Sharpe maximization
    risk_analytics.py                # risk/sparsification reporting
  pipeline.py                        # end-to-end orchestration
  config.py                            # PipelineConfig
scripts/run_pipeline.py                # CLI entry point
tests/                                   # pytest suite
```

## Installation

```bash
pip install -e .
# or: pip install -r requirements.txt
```

Requires Python 3.10+. Core dependencies: `numpy`, `pandas`,
`scikit-learn`, `scipy`, `torch`. Real-data loading additionally needs
`yfinance` (`pip install -e ".[real-data]"`).

## Usage

Run the full pipeline end to end:

```bash
python scripts/run_pipeline.py --universe-size 382 --n-days 1512
```

```
Universe: 382 tickers, 4202 engineered features
PCA: 279 components retain 95.01% of variance
Model comparison (30-day forward return, held-out test):
  LSTM (2-layer stacked): RMSE=0.0693 IC=0.683 DirAcc=87.72%
  Multiple Linear Regression: RMSE=0.1076 IC=-0.285 DirAcc=28.07%
Dense portfolio (lambda=0): Sharpe=3.357, 31 active positions
Sparse portfolio (lambda=0.01): Sharpe=3.357, 31 active positions
Sparse portfolio turnover vs. dense: 0.000
```

(Metrics above are from a run against synthetic data and will vary with
`--seed`; they illustrate the pipeline mechanics, not a real trading
claim.)

Or drive it programmatically:

```python
from portfolio_ml.config import PipelineConfig
from portfolio_ml.pipeline import run_pipeline, summarize

config = PipelineConfig(universe_size=382, n_days=1512, lasso_lambda=0.02)
results = run_pipeline(config)
print(summarize(results))

# Sparsity/Sharpe frontier
for r in results.lambda_path:
    print(r.lambda_, r.n_nonzero, r.sharpe_ratio)
```

## Testing

```bash
pytest -q
```

The suite covers feature-count/shape invariants, PCA variance retention,
model training/prediction shapes and metrics, portfolio weight
feasibility and sparsification behavior, risk-analytic formulas on known
inputs, and a small end-to-end pipeline run.

## Notes on scope

This is a research/demonstration framework: the synthetic data generator
approximates realistic price dynamics but is not a substitute for a real
backtest, and the reported Sharpe ratios/metrics reflect the mechanics of
the pipeline rather than a claim about live trading performance. The
model-comparison and optimization stages are decoupled — expected returns
for the portfolio optimizer are estimated from historical moments by
default; swapping in the trained forecasters' predictions as `mu` is a
natural extension (see `portfolio_ml.pipeline.estimate_moments`).
