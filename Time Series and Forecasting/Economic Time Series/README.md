# Economic Time Series Analysis

A Python project for analyzing the **FRED-MD Monthly Macroeconomic Database** published by the Federal Reserve Bank of St. Louis. The project examines a broad panel of U.S. macroeconomic indicators and uses principal-component factors in direct multi-horizon forecasting of industrial production growth.

## Dataset

FRED-MD is a monthly macroeconomic panel covering areas such as output and income, labor markets, housing, consumption, orders and inventories, money and credit, interest and exchange rates, prices, and the stock market. The official CSV is updated over time, so the number of available observations and series can change between downloads.

- Official dataset page: https://www.stlouisfed.org/research/economists/mccracken/fred-databases
- Direct current CSV: https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/current.csv
- Research paper: McCracken and Ng, *FRED-MD: A Monthly Database for Macroeconomic Research* (2015): https://files.stlouisfed.org/files/htdocs/fred-databases/fredmd.pdf

The raw CSV includes a transformation-code row. The script reads and applies the official FRED-MD codes before conducting the main analysis. The downloaded file is stored locally and is not committed to version control.

## Project Structure

```text
05. Economic-Time-Series/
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

The `data/` and `outputs/` directories are created automatically when the script runs.

## Analysis

The project includes data profiling, missing-value summaries, official FRED-MD transformations, time-series visualization, selected-series correlation analysis, and Augmented Dickey-Fuller (ADF) and KPSS stationarity tests.

The forecasting experiment uses `INDPRO` (industrial production) by default. It compares a persistence benchmark with a PCA factor regression at 1-, 3-, 6-, and 12-month horizons. Principal components are extracted from the other transformed macroeconomic series. Imputation, scaling, and PCA are fitted on the training sample only. The chronological split prevents future target observations from entering model training.

Forecasts are made for the **officially transformed INDPRO series**, not directly for the untransformed industrial production index level. The FRED-MD transformation code for a series is read from the downloaded file rather than hard-coded.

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

Run the analysis using the current FRED-MD release:

```bash
python main.py
```

Download the current release again:

```bash
python main.py --refresh
```

Start the analysis from a specific date:

```bash
python main.py --start 1980-01-01
```

Change the forecast target, horizons, factor count, or test fraction:

```bash
python main.py --target INDPRO --horizons 1 3 6 12 --factors 5 --test-fraction 0.20
```

The target must be a column present in the current FRED-MD file. Forecast horizons are measured in months.

## Outputs

| File | Description |
|---|---|
| `data/raw/fred_md_current.csv` | Downloaded official source file |
| `data/processed/fred_md_transformed.csv` | Panel after official transformations |
| `outputs/series_metadata.csv` | Series names, transformation codes, and missing-value rates |
| `outputs/transform_codes.csv` | Transformation code for each series |
| `outputs/transformed_series_summary.csv` | Descriptive statistics for transformed series |
| `outputs/stationarity_tests.csv` | ADF and KPSS results for selected series |
| `outputs/forecast_metrics.csv` | Out-of-sample metrics by model and horizon |
| `outputs/forecast_predictions.csv` | Forecast origins, target dates, and predictions |
| `outputs/figures/` | Target, correlation, and forecast plots |

## Notes

FRED-MD is revised and updated. Re-running the project later may produce different observations, series coverage, and metrics. For reproducible research, retain the downloaded CSV and record the download date or archive a specific historical vintage from the official dataset page.

The forecast comparison is a teaching and analysis exercise, not a claim that the PCA factor regression is the best possible macroeconomic forecasting model. It does not reproduce the full evaluation protocol of a published forecasting competition.
