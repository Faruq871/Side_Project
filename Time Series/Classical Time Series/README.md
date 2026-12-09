# Classical Time Series Analysis — M3 Monthly Dataset

A Python project for exploring and forecasting monthly time series with classical statistical methods. The project uses the M3 Monthly dataset from the Monash Time Series Forecasting Repository, distributed through Zenodo.

## Dataset

The M3 Monthly dataset contains 1,428 univariate monthly time series from six domains: demographic, finance, industry, macro, micro, and other. The archive provides the data in the Monash `.tsf` format and specifies an 18-month forecasting horizon.

- **Dataset:** M3 Monthly
- **Number of series:** 1,428
- **Frequency:** Monthly
- **Forecast horizon:** 18 months
- **Format:** `.tsf` inside a ZIP archive
- **Source:** [Monash Time Series Forecasting Repository — M3 Monthly](https://zenodo.org/records/4656298)
- **DOI:** [10.5281/zenodo.4656298](https://doi.org/10.5281/zenodo.4656298)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset is downloaded automatically the first time `main.py` runs. The original ZIP and extracted `.tsf` file are stored in `data/raw/`.

## Project Structure

```text
01. Classical-Time-Series/
├── README.md
├── main.py
├── requirements.txt
├── data/
│   └── raw/
└── outputs/
    ├── figures/
    ├── benchmark_details.csv
    ├── benchmark_summary.csv
    └── *_forecasts.csv
```

The `data/` and `outputs/` directories are created automatically when the program runs.

## Installation

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The program opens an interactive menu:

| Option | Description |
|---|---|
| `1` | Dataset overview and series-length distribution |
| `2` | Explore one series with descriptive statistics, the Augmented Dickey-Fuller test, ACF, PACF, and STL decomposition |
| `3` | Generate an 18-month forecast for one selected series |
| `4` | Compare forecasting models using a holdout evaluation |
| `5` | Exit |

## Methods

The project includes the following forecasting methods:

- **Naive:** repeats the final observed value.
- **Seasonal Naive:** repeats the latest 12-month seasonal cycle.
- **Drift:** extrapolates the average change between the first and last observations.
- **Holt-Winters:** additive trend and additive seasonality with a damped trend.
- **ARIMA(1,1,1):** a fixed-order autoregressive integrated moving-average model.

The diagnostic workflow also includes rolling means, the Augmented Dickey-Fuller stationarity test, autocorrelation (ACF), partial autocorrelation (PACF), and STL seasonal decomposition.

## Evaluation

The benchmark option reserves the last 18 observations of each selected series as a test segment and fits models to the preceding observations. It reports:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Symmetric Mean Absolute Percentage Error (sMAPE)
- Mean Absolute Scaled Error (MASE)

By default, the benchmark evaluates a reproducible random sample of 100 series. Enter `all` when prompted to evaluate all available series. Full evaluation may take considerably longer because several statistical models are fitted separately for each series.

**Evaluation note:** this is a project-defined holdout split created from the observations available in the downloaded archive. It should not be described as a reproduction of the original M3 competition's official train/test evaluation unless the original competition split is independently reconstructed.

## Output

Generated files are written to `outputs/`:

- `*_forecasts.csv`: forecasts for the selected series and each model that fitted successfully.
- `benchmark_details.csv`: metrics for each series-model combination.
- `benchmark_summary.csv`: average benchmark metrics by model.
- `figures/`: diagnostic, decomposition, forecast, and model-comparison plots.

## References

Makridakis, S., & Hibon, M. (2000). The M3-Competition: Results, conclusions and implications. *International Journal of Forecasting, 16*(4), 451–476. https://doi.org/10.1016/S0169-2070(00)00057-1

Godahewa, R., Bergmeir, C., Webb, G. I., Hyndman, R. J., & Montero-Manso, P. (2021). The Monash Time Series Forecasting Archive. *Neural Information Processing Systems Track on Datasets and Benchmarks*.
