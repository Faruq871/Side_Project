# Financial Time Series Analysis — S&P 500

A Python project for analyzing daily S&P 500 index observations from the Federal Reserve Bank of St. Louis' FRED database. The project focuses on financial returns, volatility behavior, statistical diagnostics, and GARCH modeling.

## Dataset

| Field | Description |
|---|---|
| Dataset | S&P 500 (`SP500`) |
| Provider | FRED, Federal Reserve Bank of St. Louis |
| Underlying source | S&P Dow Jones Indices LLC |
| Frequency | Daily market close |
| Units | Index points |
| Series ID | `SP500` |
| Official page | https://fred.stlouisfed.org/series/SP500 |
| Download endpoint | https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500 |

FRED currently provides ten years of daily history for this S&P and Dow Jones series. The series is a **price index**, not a total-return index; dividends are not included. FRED's series page also identifies the observations as copyrighted and states that pre-approval is required for certain uses. Review the current series notes and applicable S&P Dow Jones Indices terms before redistributing data, publishing it, or using it commercially. This project downloads the observations at runtime and does not include a copy of the dataset.

## Project objectives

The analysis is designed around the behavior of financial returns rather than treating the index level as an ordinary forecasting target.

1. Retrieve and cache the daily index observations.
2. Inspect the index level, daily simple returns, and daily log returns.
3. Examine return distribution, skewness, kurtosis, drawdowns, and annualized volatility.
4. Test index levels and returns for stationarity using ADF and KPSS tests.
5. Examine serial dependence and volatility clustering with Ljung–Box and ARCH LM tests.
6. Fit GARCH(1,1) models with Gaussian and Student-t innovations and compare information criteria.
7. Generate one-step-ahead out-of-sample conditional variance forecasts using a chronological holdout.

## Project structure

```text
02. Financial-Time-Series/
├── README.md
├── main.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
└── outputs/
    └── figures/
```

The `data/` and `outputs/` directories are created automatically. The downloaded CSV is cached under `data/raw/`; processed returns and model outputs are saved separately.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the full analysis:

```bash
python main.py
```

Force a fresh download:

```bash
python main.py --refresh
```

Restrict the analysis to a date range within the history available from FRED:

```bash
python main.py --start 2018-01-01 --end 2026-12-09
```

The dates above are examples. The available start and end dates depend on the data currently supplied by FRED.

## Methods and interpretation

### Returns

Simple returns are calculated as

\[
R_t = 100\left(\frac{P_t}{P_{t-1}} - 1\right),
\]

and log returns as

\[
r_t = 100\left[\ln(P_t)-\ln(P_{t-1})\right].
\]

Returns are expressed in percentage points. The annualized sample volatility is calculated using the conventional 252-trading-day scaling.

### Statistical diagnostics

ADF and KPSS tests are applied separately to the index level and log returns. Their null hypotheses differ: ADF tests for a unit root, whereas KPSS tests for level or trend stationarity depending on the selected specification. Ljung–Box tests examine serial correlation in returns and squared returns. The ARCH LM test checks for autoregressive conditional heteroskedasticity.

### Volatility modeling

The project estimates GARCH(1,1) models with a constant conditional mean and either Gaussian or Student-t innovations. The model with the lower in-sample BIC is selected for the holdout exercise. The holdout is chronological (the final 20% of observations); future observations are never used to fit the model parameters.

One-step-ahead conditional variance forecasts are generated recursively with the fitted in-sample parameters. Squared returns are used only as a noisy proxy for daily realized variance when calculating holdout diagnostics. They are not a direct observation of latent volatility. MSE and QLIKE are reported as descriptive forecast scores, not proof that one model is universally superior.

## Output files

| Output | Description |
|---|---|
| `data/raw/SP500.csv` | Cached source observations downloaded from FRED |
| `data/processed/sp500_returns.csv` | Index level and calculated returns |
| `outputs/descriptive_statistics.csv` | Summary statistics for index and returns |
| `outputs/stationarity_tests.csv` | ADF and KPSS test results |
| `outputs/diagnostic_tests.csv` | Ljung–Box and ARCH LM results |
| `outputs/garch_model_comparison.csv` | Gaussian and Student-t GARCH comparison |
| `outputs/holdout_volatility_forecasts.csv` | One-step-ahead holdout variance forecasts |
| `outputs/holdout_metrics.csv` | Holdout variance forecast scores |
| `outputs/figures/` | Generated analysis charts |

## Limitations

- The FRED `SP500` series currently has only ten years of daily history, which limits the number of market regimes available for analysis.
- It is a price index and excludes dividends; it should not be interpreted as total investor return.
- The index level is not an OHLCV dataset. It does not provide daily open, high, low, close, or trading volume.
- Trading holidays and weekends are not observations. Missing non-trading dates are not forward-filled.
- Squared daily returns are a noisy proxy for realized variance. High-frequency intraday data would be needed for a more precise realized-volatility measure.
- GARCH estimates are sensitive to the sample period, distributional assumptions, and model specification.

## References

- FRED, S&P 500 (`SP500`): https://fred.stlouisfed.org/series/SP500
- FRED, Downloading Data: https://fred.stlouisfed.org/help/data/downloading/using-the-download-data-link/
- ARCH Python package documentation: https://arch.readthedocs.io/
- Statsmodels time-series documentation: https://www.statsmodels.org/stable/tsa.html
