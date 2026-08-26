# Stock Prediction, Portfolio Optimization & Risk Management

## 1. Project Overview

This project implements an end-to-end quantitative finance pipeline that combines:

1. Historical stock-market data
2. Financial feature engineering
3. Dimensionality reduction using PCA
4. Machine-learning-based stock return forecasting
5. Portfolio optimization
6. Portfolio performance evaluation
7. Market-risk measurement and validation

The central idea is:

**Market-wide information → individual stock return forecasts → expected-return vector μ → portfolio optimization → portfolio risk analysis**

The project is designed around a universe of **382 stocks**.

---

## 2. Core Objective

The project does **not** simply attempt to predict the overall market.

Instead, information from the complete stock universe is used to estimate the future return of each individual stock.

For stock `i` at time `t`, the forecasting target is:

\[
y_{i,t} = \frac{P_{i,t+H}}{P_{i,t}} - 1
\]

where:

- \(P_{i,t}\) = stock price at time \(t\)
- \(P_{i,t+H}\) = future price after the forecast horizon \(H\)
- \(y_{i,t}\) = realized future return

The forecasting stage produces:

\[
\hat y_1,\hat y_2,\ldots,\hat y_{382}
\]

These stock-level forecasts form the expected-return vector:

\[
\mu =
[\hat y_1,\hat y_2,\ldots,\hat y_{382}]^T
\]

This vector is then combined with the covariance matrix \(\Sigma\) for portfolio optimization.

---

# 3. End-to-End Pipeline

```text
Historical OHLCV Data
        │
        ▼
Feature Engineering
        │
        ▼
11 Features × 382 Stocks
        │
        ▼
4,202 Features per Date
        │
        ▼
Standardization
        │
        ▼
PCA
        │
        ▼
Reduced Feature Representation
        │
        ▼
20-Day Rolling Sequences
        │
        ▼
Forecasting Models
 ┌──────┼───────────────┐
 ▼      ▼               ▼
MA   Linear/Ridge      LSTM
 └──────┼───────────────┘
        ▼
Stock-Level Future Return Predictions
        │
        ▼
382 Predicted Returns
        │
        ▼
Expected Return Vector μ
        │
        ├──────────────┐
        ▼              ▼
Covariance Matrix Σ   Risk-Free Rate
        │              │
        └──────┬───────┘
               ▼
      Portfolio Optimization
               │
               ▼
        Portfolio Weights w
               │
               ▼
      Portfolio Return Series
               │
        ┌──────┼─────────────┐
        ▼      ▼             ▼
   Performance  VaR/ES   Stress Testing
        │
        ▼
    VaR Backtesting
        │
        ▼
     Kupiec Test
```

---

# 4. Data

The project uses historical OHLCV information:

- Open
- High
- Low
- Close / Adjusted Close
- Volume

The stock universe contains **382 stocks**.

The adjusted close/price series is used for return-based calculations where appropriate.

---

# 5. Feature Engineering

For every stock, 11 features are engineered.

Therefore:

\[
382 \times 11 = 4,202
\]

features are available per date.

## Feature Set

### 1. 1-Day Return

\[
R_{1,t} = \frac{P_t}{P_{t-1}} - 1
\]

Measures the most recent daily price movement.

### 2. 5-Day Return

\[
R_{5,t} = \frac{P_t}{P_{t-5}} - 1
\]

Measures short-term momentum.

### 3. 10-Day Return

\[
R_{10,t} = \frac{P_t}{P_{t-10}} - 1
\]

Captures medium-short-term momentum.

### 4. 20-Day Return

\[
R_{20,t} = \frac{P_t}{P_{t-20}} - 1
\]

Captures approximately one trading month's momentum.

### 5. 5-Day Volatility

The standard deviation of recent daily returns:

\[
\sigma_{5,t}=Std(R_{t-4},...,R_t)
\]

Measures recent short-term risk.

### 6. 20-Day Volatility

\[
\sigma_{20,t}=Std(R_{t-19},...,R_t)
\]

Measures longer-window volatility.

### 7. 5-Day Moving Average

\[
MA_{5,t} =
\frac{1}{5}\sum_{j=0}^{4}P_{t-j}
\]

Captures the recent price trend.

### 8. 20-Day Moving Average

\[
MA_{20,t} =
\frac{1}{20}\sum_{j=0}^{19}P_{t-j}
\]

Captures the broader short-term trend.

### 9. Price / 5-Day MA

\[
\frac{P_t}{MA_{5,t}}
\]

Measures the current price relative to its short-term trend.

### 10. Price / 20-Day MA

\[
\frac{P_t}{MA_{20,t}}
\]

Measures the current price relative to its longer short-term trend.

### 11. 20-Day Average Volume

\[
AvgVol_{20,t} =
\frac{1}{20}\sum_{j=0}^{19}Volume_{t-j}
\]

Captures recent trading activity/liquidity.

---

# 6. What the 4,202 Features Mean

At a particular date \(t\):

\[
X_t \in \mathbb{R}^{4202}
\]

The 4,202 features do **not** represent 4,202 predicted returns.

They represent information about the current state of the complete stock universe.

For example:

```text
Stock 1  → 11 features
Stock 2  → 11 features
Stock 3  → 11 features
...
Stock 382 → 11 features

Total = 4,202 features
```

The forecasting stage transforms this information into stock-level return predictions.

---

# 7. Forecasting Target

For each stock \(i\), the target is a future return:

\[
y_{i,t} =
\frac{P_{i,t+H}}{P_{i,t}}-1
\]

The model learns the relationship:

\[
X_t \rightarrow y_{i,t}
\]

After training:

\[
X_t \rightarrow \hat y_{i,t}
\]

The predicted return is therefore a forecast, not a historical average.

---

# 8. Historical Mean Return vs Expected Return

These concepts are kept separate.

### Historical mean return

Given historical returns:

\[
R_{i,1},R_{i,2},...,R_{i,T}
\]

the historical arithmetic mean is:

\[
\bar R_i =
\frac{1}{T}\sum_{t=1}^{T}R_{i,t}
\]

This describes historical average performance.

### ML-based expected return

The forecasting model generates:

\[
\hat y_i
\]

which is used as the expected future return estimate:

\[
\mu_i \approx \hat y_i
\]

Therefore:

\[
\boxed{
\mu =
[\hat y_1,\hat y_2,\ldots,\hat y_{382}]^T
}
\]

This is the expected-return vector used by portfolio optimization.

---

# 9. Standardization

Features have very different numerical scales.

For example:

- returns may be around `0.01`
- volume may be in millions

Standardization transforms a feature using:

\[
z =
\frac{x-\mu_x}{\sigma_x}
\]

where the mean and standard deviation are estimated from the training data.

Training-set statistics must be used to avoid look-ahead/data leakage.

---

# 10. PCA

The project has 4,202 features per date, many of which can be correlated.

Principal Component Analysis (PCA) reduces dimensionality while retaining the major directions of variation.

Given standardized data \(X\), PCA is based on the covariance matrix:

\[
C =
\frac{1}{n-1}X^TX
\]

The eigenvalue problem is:

\[
Cv=\lambda v
\]

where:

- \(v\) = principal direction/eigenvector
- \(\lambda\) = corresponding eigenvalue

Components are ordered by decreasing eigenvalue.

The number of components is selected using the chosen explained-variance retention criterion, such as 95%.

Explained variance ratio for component \(k\):

\[
EVR_k =
\frac{\lambda_k}{\sum_j\lambda_j}
\]

Cumulative explained variance determines how many components are retained.

The purpose is to reduce:

\[
4,202 \rightarrow K
\]

where \(K\) is substantially smaller than 4,202.

---

# 11. Time-Series Sequence Construction

The LSTM does not consume an entire year's data as one sequence.

Instead, the project uses a **20-day rolling window**.

If each day has \(K\) PCA components, one LSTM sample has shape:

\[
20\times K
\]

For example:

```text
Sequence 1 → Days 1–20
Sequence 2 → Days 2–21
Sequence 3 → Days 3–22
...
```

The window moves forward through time.

For a dataset of \(T\) observations and forecast horizon \(H\), the number of fully labeled windows is approximately:

\[
T-20-H+1
\]

subject to the exact train/test construction.

---

# 12. LSTM Architecture

The forecasting model uses a **two-layer stacked LSTM**.

Conceptually:

```text
20 × K input sequence
        │
        ▼
   LSTM — 64 units
        │
        ▼
   LSTM — 64 units
        │
        ▼
   Dropout — 20%
        │
        ▼
   Linear output — 1
        │
        ▼
 Predicted forward return
```

## Layer 1

\[
LSTM(64)
\]

The first LSTM layer processes the 20 time steps and creates a temporal representation with 64 hidden units.

Its output sequence can be represented conceptually as:

\[
20\times64
\]

so that the second LSTM can process the temporal representation.

## Layer 2

\[
LSTM(64)
\]

The second LSTM processes the representation produced by the first layer and creates a higher-level temporal representation.

The final representation has 64 hidden values.

## Dropout

\[
Dropout(0.2)
\]

20% dropout is used as regularization to reduce overfitting.

## Output Layer

\[
Linear(1)
\]

The model produces one continuous forward-return prediction:

\[
\hat y_i
\]

The scalar output is important: the forecasting model predicts a stock-level return, and the stock-level predictions are then assembled into the 382-dimensional expected-return vector.

---

# 13. LSTM Intuition

At each time step, the LSTM receives:

\[
x_t
\]

and maintains:

- hidden state \(h_t\)
- cell state \(c_t\)

The main mechanisms are:

### Forget gate

Determines what previous information should be retained.

\[
f_t =
\sigma(W_fx_t+U_fh_{t-1}+b_f)
\]

### Input gate

Determines how much new information should enter memory.

\[
i_t =
\sigma(W_ix_t+U_ih_{t-1}+b_i)
\]

Candidate memory:

\[
\tilde c_t =
\tanh(W_cx_t+U_ch_{t-1}+b_c)
\]

### Cell state

\[
c_t =
f_t\odot c_{t-1}
+
i_t\odot\tilde c_t
\]

### Output gate

\[
o_t =
\sigma(W_ox_t+U_oh_{t-1}+b_o)
\]

and:

\[
h_t =
o_t\odot\tanh(c_t)
\]

The practical interpretation is:

**remember useful historical information, discard less useful information, incorporate new information, and pass a learned temporal representation forward.**

---

# 14. LSTM Training

The model is trained by comparing predicted future returns with realized future returns.

A typical regression loss is Mean Squared Error:

\[
MSE =
\frac{1}{n}
\sum_{i=1}^{n}
(y_i-\hat y_i)^2
\]

Training follows:

```text
20-day sequence
      ↓
LSTM
      ↓
Prediction
      ↓
Compare with actual future return
      ↓
MSE loss
      ↓
Backpropagation Through Time
      ↓
Weight update
      ↓
Repeat
```

The model uses Adam optimization in the project configuration.

Early stopping is used to reduce overfitting.

---

# 15. Stock-Level Predictions → μ

This is the most important conceptual connection in the project.

The LSTM does not directly determine portfolio weights.

For the stock-level forecasting setup, the forecasting stage produces:

\[
\hat y_1,\hat y_2,\ldots,\hat y_{382}
\]

These are assembled as:

\[
\boxed{
\mu =
\begin{bmatrix}
\hat y_1\\
\hat y_2\\
\vdots\\
\hat y_{382}
\end{bmatrix}
}
\]

Thus:

```text
4,202 market-wide features
          ↓
     forecasting
          ↓
382 individual stock forecasts
          ↓
Expected-return vector μ
```

This is the bridge between machine learning and portfolio optimization.

---

# 16. Covariance Matrix

Historical stock returns are used to estimate the covariance matrix.

For stocks \(i\) and \(j\):

\[
Cov(i,j)
=
\frac{1}{T-1}
\sum_{t=1}^{T}
(R_{i,t}-\bar R_i)
(R_{j,t}-\bar R_j)
\]

The resulting matrix is:

\[
\Sigma\in\mathbb R^{382\times382}
\]

The diagonal contains individual stock variances.

The off-diagonal elements describe how stocks move together.

---

# 17. Portfolio Optimization

Let:

\[
w=
[w_1,w_2,\ldots,w_{382}]^T
\]

be portfolio weights.

The project uses long-only fully-invested constraints:

\[
\sum_{i=1}^{382}w_i=1
\]

\[
w_i\geq0
\]

## Expected portfolio return

\[
\boxed{
E[R_p]=w^T\mu
}
\]

## Portfolio variance

\[
\boxed{
\sigma_p^2=w^T\Sigma w
}
\]

## Portfolio volatility

\[
\boxed{
\sigma_p=\sqrt{w^T\Sigma w}
}
\]

## Sharpe ratio

\[
\boxed{
S =
\frac{w^T\mu-r_f}
{\sqrt{w^T\Sigma w}}
}
\]

---

# 18. Maximum Sharpe Portfolio

The maximum-Sharpe problem is:

\[
\max_w
\frac{w^T\mu-r_f}
{\sqrt{w^T\Sigma w}}
\]

subject to:

\[
\sum_iw_i=1
\]

\[
w_i\geq0
\]

The optimizer searches for the portfolio providing the best expected excess return per unit of risk.

---

# 19. Global Minimum Variance Portfolio (GMVP)

The GMVP minimizes portfolio variance:

\[
\boxed{
\min_w w^T\Sigma w
}
\]

subject to:

\[
\sum_iw_i=1
\]

\[
w_i\geq0
\]

Unlike maximum Sharpe optimization, the GMVP focuses purely on minimizing risk.

---

# 20. Efficient Frontier

The efficient frontier represents portfolios that provide the best achievable expected return for different levels of risk.

For each portfolio:

\[
x=\sigma_p
\]

\[
y=w^T\mu
\]

The upper efficient boundary represents portfolios that are not dominated by another feasible portfolio.

---

# 21. SLSQP

The optimization problems are solved using Sequential Least Squares Programming (SLSQP).

SLSQP is suitable because the project contains:

- equality constraints
- inequality/bound constraints
- nonlinear objectives

For maximum Sharpe, a minimizer can optimize:

\[
-\frac{w^T\mu-r_f}
{\sqrt{w^T\Sigma w}}
\]

because minimizing negative Sharpe is equivalent to maximizing Sharpe.

---

# 22. L1 Regularization and Sparsity

L1 regularization is often associated with sparse solutions:

\[
\lambda\|w\|_1
\]

However, under the project's constraints:

\[
w_i\geq0
\]

and:

\[
\sum_iw_i=1
\]

we have:

\[
\|w\|_1
=
\sum_i|w_i|
=
\sum_iw_i
=
1
\]

Therefore:

\[
\lambda\|w\|_1=\lambda
\]

which is a constant.

### Important consequence

Adding an exact L1 penalty to the objective **does not change the optimizer** under long-only fully-invested constraints.

Therefore, it should not be described as an effective sparsity mechanism in this exact formulation.

If sparsity is required, a different constraint or regularization formulation would be necessary.

---

# 23. Portfolio Return Series

Once optimized weights are obtained:

\[
w^*
\]

the realized portfolio return on day \(t\) is:

\[
\boxed{
R_{p,t}=w^{*T}R_t
}
\]

This produces a time series:

\[
R_{p,1},R_{p,2},...,R_{p,T}
\]

This series is used for performance and risk analysis.

---

# 24. Annualized Return

If portfolio wealth changes from \(W_0\) to \(W_T\) over \(Y\) years:

\[
\boxed{
R_{ann}
=
\left(\frac{W_T}{W_0}\right)^{1/Y}-1
}
\]

---

# 25. Annualized Volatility

For daily return volatility \(\sigma_d\):

\[
\boxed{
\sigma_{ann}=\sigma_d\sqrt{252}
}
\]

assuming approximately 252 trading days per year.

---

# 26. Maximum Drawdown

Let:

\[
Peak_t=\max_{s\leq t}W_s
\]

Then drawdown is:

\[
DD_t=
\frac{W_t-Peak_t}{Peak_t}
\]

Maximum Drawdown is:

\[
\boxed{
MDD=\min_t DD_t
}
\]

It measures the largest peak-to-trough decline.

---

# 27. Historical VaR

Historical VaR uses the empirical distribution of realized portfolio returns.

For 95% VaR, the lower 5% tail of historical returns is examined.

No normality assumption is required.

The exact sign convention should be kept consistent throughout the implementation.

---

# 28. Parametric VaR

Parametric VaR assumes a specified distribution, commonly a normal distribution.

For portfolio return mean \(\mu_p\), volatility \(\sigma_p\), and lower-tail quantile \(z_\alpha\):

\[
VaR_\alpha
=
-(\mu_p+z_\alpha\sigma_p)
\]

under a loss-positive convention.

For 95% VaR:

\[
z_{0.05}\approx-1.645
\]

---

# 29. Monte Carlo VaR

Monte Carlo VaR estimates the loss distribution through simulation.

Conceptually:

```text
Estimate model parameters
        ↓
Generate many possible scenarios
        ↓
Calculate portfolio returns/losses
        ↓
Sort simulated losses
        ↓
Take required percentile
```

This allows the tail risk to be estimated from simulated scenarios rather than only historical observations.

---

# 30. Expected Shortfall

VaR identifies a tail threshold.

Expected Shortfall measures the average loss beyond that threshold.

For a 95% confidence level:

\[
\boxed{
ES_{95}
=
E[L\mid L>VaR_{95}]
}
\]

under a loss-positive convention.

ES therefore provides additional information about the severity of extreme losses.

---

# 31. Stress Testing

Stress testing evaluates portfolio behavior under deliberately severe scenarios.

Examples include:

- large market declines
- increased volatility
- adverse factor movements
- severe correlated sell-offs

The objective is:

\[
\boxed{
\text{What happens to the portfolio under an extreme scenario?}
}
\]

Stress testing complements statistical VaR because it does not rely exclusively on ordinary historical probability assumptions.

---

# 32. VaR Backtesting

VaR forecasts can be checked against realized losses.

For 95% VaR:

\[
p=0.05
\]

is the expected violation probability.

If 100 observations are evaluated, the expected number of violations is approximately:

\[
100(0.05)=5
\]

The observed number of violations can be compared with the expected rate.

---

# 33. Kupiec Test

The Kupiec Proportion of Failures test evaluates whether the observed VaR violation frequency is statistically consistent with the expected probability.

If:

- \(N\) = total observations
- \(x\) = observed violations
- \(p\) = expected violation probability

then:

\[
\hat p=\frac{x}{N}
\]

The likelihood-ratio statistic is:

\[
LR_{POF}
=
-2\ln
\left[
\frac{
(1-p)^{N-x}p^x
}{
(1-\hat p)^{N-x}\hat p^x
}
\right]
\]

Under the null hypothesis, the statistic is asymptotically:

\[
\chi^2_1
\]

A significant result indicates that the observed violation frequency is inconsistent with the expected VaR coverage.

---

# 34. Machine Learning Evaluation

The forecasting models are evaluated using several metrics.

## MSE

\[
MSE=
\frac1n\sum_i(y_i-\hat y_i)^2
\]

## RMSE

\[
RMSE=\sqrt{MSE}
\]

## MAE

\[
MAE=
\frac1n\sum_i|y_i-\hat y_i|
\]

## R²

Measures predictive explanatory power relative to a baseline.

## Directional Accuracy

Measures how often the predicted and actual return have the same sign.

\[
DA=
\frac{\#\{\operatorname{sign}(\hat y_i)=\operatorname{sign}(y_i)\}}
{n}
\]

## Information Coefficient

Measures the cross-sectional association between predicted and realized returns. Depending on implementation, this may use Pearson or rank correlation.

---

# 35. Baseline and Forecasting Models

The project compares increasingly sophisticated approaches.

### Moving Average Baseline

A simple benchmark that establishes whether a complex forecasting model provides meaningful improvement over a basic historical-price approach.

### Multiple Linear Regression

Models future return as a linear function of the predictors:

\[
\hat y=
\beta_0+\beta_1X_1+\cdots+\beta_kX_k
\]

### Ridge Regression

Adds an L2 penalty:

\[
\min_\beta
\left[
\sum_i(y_i-\hat y_i)^2+
\lambda\sum_j\beta_j^2
\right]
\]

This helps control coefficient magnitude and multicollinearity.

### LSTM

Uses the 20-day sequence to model temporal dependencies that a static linear model does not explicitly represent.

---

# 36. Complete Conceptual Example

For one prediction date:

```text
OHLCV data
   ↓
11 features per stock
   ↓
382 stocks × 11
   ↓
4,202 features
   ↓
Standardization
   ↓
PCA
   ↓
K components
   ↓
Last 20 observations
   ↓
20 × K sequence
   ↓
LSTM(64)
   ↓
LSTM(64)
   ↓
Dropout(0.20)
   ↓
Linear(1)
   ↓
Stock-level predicted return
```

Repeating the stock-level forecasting process gives:

```text
Stock 1 → ŷ₁
Stock 2 → ŷ₂
...
Stock 382 → ŷ₃₈₂
```

Then:

\[
\boxed{
\mu=
[\hat y_1,\hat y_2,\ldots,\hat y_{382}]^T
}
\]

Then:

```text
μ + Σ + constraints
        ↓
   SLSQP optimizer
        ↓
   portfolio weights
        ↓
realized portfolio returns
        ↓
performance + risk analysis
```

---

# 37. Why This Project Is Financially Meaningful

The project combines three distinct quantitative tasks:

### Forecasting

> What might each stock return?

### Portfolio construction

> Given those forecasts and asset co-movements, how should capital be allocated?

### Risk management

> How much risk does the resulting portfolio actually carry, especially in the tail?

This creates an end-to-end framework rather than an isolated stock-prediction model.

---

# 38. Key Assumptions

The project relies on several practical assumptions:

- Historical relationships provide useful information about future behavior.
- Engineered technical features contain predictive information.
- PCA can reduce dimensionality without eliminating the information most useful for forecasting.
- Historical covariance is a useful estimate of future co-movement.
- Optimization inputs are sufficiently stable for portfolio construction.
- Risk estimates depend on their respective distributional/historical assumptions.
- Backtesting provides evidence about the adequacy of the chosen VaR methodology.

These assumptions should be acknowledged rather than presenting model outputs as guaranteed forecasts.

---

# 39. Important Limitations

### Market non-stationarity

Financial relationships can change over time.

### Prediction noise

Short-horizon stock-return prediction is inherently difficult.

### High dimensionality

The original 4,202-feature representation can contain substantial redundancy.

### Covariance estimation

With 382 stocks, covariance estimation can be unstable without sufficient history and appropriate estimation techniques.

### Transaction costs

A theoretical optimizer may generate trades that would be costly in real implementation.

### Model risk

Different forecasting and risk assumptions can produce different portfolio decisions.

### Backtest limitations

Historical backtests do not guarantee future performance.

---

# 40. Project Structure

A recommended repository structure is:

```text
stock-prediction-portfolio-risk/
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_preprocessing_pca.ipynb
│   ├── 04_forecasting_models.ipynb
│   ├── 05_lstm_forecasting.ipynb
│   ├── 06_portfolio_optimization.ipynb
│   └── 07_risk_analysis.ipynb
│
├── src/
│   ├── data.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── lstm.py
│   ├── portfolio.py
│   └── risk.py
│
├── results/
│   ├── forecasts/
│   ├── portfolios/
│   └── risk/
│
├── requirements.txt
└── README.md
```

The exact structure should be adjusted to match the repository implementation.

---

# 41. Interview Summary

The entire project can be explained in five stages:

### 1. Information

OHLCV data is transformed into:

\[
382\times11=4,202
\]

features.

### 2. Forecasting

The features are standardized, reduced with PCA, converted into 20-day sequences, and used by forecasting models including the stacked LSTM.

### 3. Expected Returns

Stock-level predictions are assembled into:

\[
\mu=
[\hat y_1,\ldots,\hat y_{382}]^T
\]

### 4. Portfolio Construction

\[
\mu+\Sigma
\rightarrow
\text{mean-variance optimization}
\rightarrow
w
\]

### 5. Risk Management

The resulting portfolio is evaluated using:

- annualized return
- volatility
- drawdown
- Historical VaR
- Parametric VaR
- Monte Carlo VaR
- Expected Shortfall
- stress testing
- VaR backtesting
- Kupiec test

---

# 42. One-Minute UBS Explanation

> "I developed an end-to-end quantitative investment and risk-management pipeline using a universe of 382 stocks. Starting with OHLCV data, I engineered 11 features per stock, giving 4,202 cross-sectional features per date. Because of the high dimensionality and feature correlation, I standardized the variables and applied PCA. For temporal forecasting, I constructed rolling 20-day sequences and compared a moving-average benchmark, linear models, Ridge regression and a two-layer LSTM with 64 units per layer. The forecasting stage produces stock-level future-return estimates, which are assembled into the expected-return vector μ. I combine μ with the 382-by-382 covariance matrix in constrained mean-variance optimization using SLSQP to obtain portfolio weights. I then evaluate the realized portfolio using return, volatility and drawdown metrics and perform risk analysis using Historical, Parametric and Monte Carlo VaR, Expected Shortfall, stress testing and VaR backtesting with the Kupiec test."

---

## Core Mental Model

```text
             DATA
               ↓
        4,202 FEATURES
               ↓
        PCA / REDUCTION
               ↓
        20-DAY SEQUENCES
               ↓
         FORECASTING
               ↓
     382 STOCK PREDICTIONS
               ↓
              μ
               ↓
        + COVARIANCE Σ
               ↓
        OPTIMIZATION
               ↓
          WEIGHTS w
               ↓
        PORTFOLIO RETURNS
               ↓
        PERFORMANCE + RISK
               ↓
       VaR BACKTESTING
```

**The central connection is:**

\[
\boxed{
\text{Market-wide features}
\rightarrow
\text{individual stock forecasts}
\rightarrow
\mu
\rightarrow
\text{portfolio weights}
\rightarrow
\text{risk}
}
\]

This README deliberately keeps the forecasting-to-portfolio connection explicit and does **not** describe the model as simply "predicting the market."
