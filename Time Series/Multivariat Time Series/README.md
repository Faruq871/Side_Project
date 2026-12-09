# Multivariate Time Series Analysis with ETTm1

A Python project for exploring multivariate time-series data and forecasting electricity transformer oil temperature from six load measurements.

## Dataset

This project uses **ETTm1**, part of the Electricity Transformer (ETT) dataset introduced with the Informer research. ETTm1 contains observations recorded at 15-minute intervals. Its columns are:

| Column | Description |
| --- | --- |
| `date` | Observation timestamp |
| `HUFL` | High Useful Load |
| `HULL` | High Useless Load |
| `MUFL` | Middle Useful Load |
| `MULL` | Middle Useless Load |
| `LUFL` | Low Useful Load |
| `LULL` | Low Useless Load |
| `OT` | Transformer oil temperature; forecasting target |

The dataset contains 69,680 observations and covers July 2016 to June 2018. The six load variables are modeled jointly with `OT`, so the project is multivariate rather than a univariate temperature-only exercise.

**Primary source:** [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset)  
**Direct CSV:** [ETTm1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv)  
**Research paper:** Zhou et al., [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436), AAAI 2021.

The source repository asks users of the dataset to cite the Informer paper. Check the repository's current license and attribution requirements before redistributing the source data.

## Project Scope

The main task is to forecast `OT` for the next 96 observations (one day at 15-minute frequency) using the six load measurements and the historical behavior of all seven variables.

The workflow includes:

1. Downloading and validating the source CSV.
2. Inspecting timestamps, missing observations, and descriptive statistics.
3. Plotting the target series, cross-variable correlations, and average daily profile.
4. Applying STL decomposition to the target with a daily seasonal period of 96 observations.
5. Testing each variable for stationarity with ADF and KPSS.
6. Selecting a VAR lag order by AIC using training data only.
7. Comparing persistence and seasonal-naive baselines with a multivariate VAR model.
8. Testing whether load variables Granger-predict oil temperature within the fitted VAR.
9. Evaluating forecasts with MAE, RMSE, sMAPE, and MASE.

Granger-causality results describe predictive precedence conditional on the fitted model. They do **not** establish physical or structural causation.

## Project Structure

```text
03. Multivariate-Time-Series/
├── README.md
├── main.py
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       └── ETTm1.csv              # downloaded automatically
└── outputs/
    ├── dataset_summary.csv
    ├── descriptive_statistics.csv
    ├── stationarity_tests.csv
    ├── granger_causality.csv
    ├── forecast_metrics.csv
    ├── test_forecasts.csv
    └── figures/
        ├── target_history.png
        ├── correlation_matrix.png
        ├── daily_profile.png
        ├── stl_decomposition.png
        └── test_forecast.png
```

The `data/raw/` and `outputs/` directories are created automatically when the program runs. The downloaded source CSV and generated outputs are excluded from Git by default.

## Installation

Use Python 3.10 or later. From this directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the complete workflow:

```bash
python main.py
```

Download the source dataset again:

```bash
python main.py --refresh
```

Change the forecast horizon or the maximum VAR lag considered by AIC:

```bash
python main.py --horizon 192 --maxlags 12
```

At 15-minute frequency, 96 observations represent one day and 192 represent two days.

If automatic download is unavailable, download `ETTm1.csv` from the direct CSV link above and place it at `data/raw/ETTm1.csv`.

## Methodology

### Chronological split

The complete series is divided in timestamp order: 70% training, 15% validation, and 15% test. No random shuffling is used. This is a project-specific split across the full available file; it is not intended to reproduce every benchmark split used in the original Informer experiments.

### Forecasting protocol

The VAR order is selected by AIC on the training segment. A validation forecast is generated from the end of the training segment. The final VAR is then refitted on training plus validation data and evaluated on the first `horizon` observations of the test segment. The reported test result is a fixed-origin multi-step forecast, not a rolling one-step evaluation.

All variables are standardized before VAR fitting. The scaler used for each forecast is fitted only on the historical segment available at that forecast origin.

### Models

- **Naive:** repeats the final observed target value.
- **Seasonal Naive (96):** repeats the most recent daily pattern.
- **VAR:** jointly models all six load measurements and oil temperature.

### Metrics

- **MAE:** mean absolute forecast error.
- **RMSE:** root mean squared forecast error.
- **sMAPE:** symmetric mean absolute percentage error.
- **MASE:** mean absolute error scaled by the in-sample daily seasonal-naive error.

## Notes and Limitations

- The dataset is a historical research dataset, not a live transformer monitoring feed.
- The `OT` column is the forecast target; the six load columns are treated as endogenous variables in the VAR system.
- A VAR model can become computationally expensive as the number of variables and lag order increase.
- A fixed-origin 96-step evaluation is useful for a clear baseline comparison, but a fuller study should also evaluate multiple rolling forecast origins and additional multivariate models.
- Statistical association and Granger predictability should not be interpreted as engineering causality.

## Reference

Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., and Zhang, W. (2021). *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*. Proceedings of the AAAI Conference on Artificial Intelligence, 35(12), 11106–11115. https://doi.org/10.1609/aaai.v35i12.17325
