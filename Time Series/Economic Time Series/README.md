# Energy Time Series Analysis

An electricity demand analysis and short-term forecasting project using the **Open Power System Data (OPSD) Time Series** package. The project focuses on Germany and uses one source dataset: the hourly single-index CSV file.

## Dataset

- **Provider:** Open Power System Data (OPSD)
- **Package:** Time series, version `2020-10-06`
- **File:** `time_series_60min_singleindex.csv`
- **Resolution:** Hourly
- **Geographical coverage:** 32 European countries in the full source file
- **Project scope:** Germany's hourly electricity demand, with wind and solar generation used for contextual analysis
- **Reference period:** 2015 to mid-2020 for this package version
- **Source:** https://data.open-power-system-data.org/time_series/2020-10-06/
- **DOI:** https://doi.org/10.25832/time_series/2020-10-06

The source file is approximately 124 MB. The script downloads it automatically on the first run and stores it in `data/raw/`. The complete source file is not committed to this repository.

### Variables

The analysis uses the following fields when they are present in the downloaded file:

| Field | Description |
|---|---|
| `utc_timestamp` | Timestamp in Coordinated Universal Time; used as the time index |
| `DE_load_actual_entsoe_transparency` | Actual electricity load in Germany, MW; forecasting target |
| `DE_load_forecast_entsoe_transparency` | Day-ahead electricity load forecast in Germany, MW; descriptive comparison only |
| `DE_solar_generation_actual` | Actual solar generation in Germany, MW; descriptive analysis only |
| `DE_wind_generation_actual` | Actual wind generation in Germany, MW; descriptive analysis only |
| `DE_LU_price_day_ahead` | Day-ahead electricity price for the DE-LU bidding zone, EUR/MWh; descriptive analysis only |

Some columns may contain missing values. The script checks the downloaded schema and reports available fields rather than assuming every optional series is complete.

## Research Questions

1. What daily, weekly, and annual patterns are visible in German electricity demand?
2. How does observed electricity demand vary alongside wind and solar generation?
3. How accurately can hourly electricity demand be predicted from recent demand history and calendar variables?
4. Do machine-learning models improve on simple daily and weekly seasonal-naive baselines?

## Methods

- Timestamp validation, chronological sorting, duplicate detection, and missing-value analysis
- Hourly demand visualization and calendar-based seasonal profiles
- Wind and solar generation context, including an explicitly labelled wind-and-solar-to-load ratio
- Lag features at 1, 2, 3, 24, 48, 168, and 336 hours
- Rolling demand averages calculated using past observations only
- Calendar features with cyclical encodings
- Seasonal-naive baselines (24-hour and 168-hour lags)
- Ridge regression
- Histogram-based gradient boosting regression
- Chronological holdout evaluation using MAE, RMSE, sMAPE, and MASE

The forecasting experiment is a **rolling one-step-ahead evaluation**. At each test timestamp, the previous observed load is available to form lag features. This is not a fixed-origin 30-day-ahead forecast. Actual wind and solar generation at the forecast timestamp are not used as predictors, because they would not be known in advance in an operational forecast.

## Project Structure

```text
04. Energy-Time-Series/
├── README.md
├── main.py
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       └── time_series_60min_singleindex.csv
└── outputs/
    ├── figures/
    ├── data_quality_report.csv
    ├── seasonal_profiles.csv
    ├── model_metrics.csv
    └── forecast_results.csv
```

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

Run the full analysis. The source CSV is downloaded automatically if it is not already present:

```bash
python main.py
```

Choose the number of final days used for the chronological test period:

```bash
python main.py --test-days 60
```

Force a fresh download of the source dataset:

```bash
python main.py --refresh
```

Use a local copy of the official CSV instead of downloading it:

```bash
python main.py --data-file path/to/time_series_60min_singleindex.csv
```

## Outputs

- `outputs/data_quality_report.csv` — date range, row count, duplicate count, and missingness summary
- `outputs/seasonal_profiles.csv` — mean demand by hour, weekday, and month
- `outputs/model_metrics.csv` — holdout metrics for all forecasting models
- `outputs/forecast_results.csv` — actual demand and model predictions for the test period
- `outputs/figures/` — demand, generation context, seasonal profiles, and forecast comparison plots

## Interpretation Notes and Limitations

- The selected OPSD package version covers 2015 to mid-2020. It is suitable for a historical forecasting exercise, but it is not a current operational dataset.
- The full CSV covers multiple European regions; this project filters the Germany-specific fields from that single source file.
- Germany's timestamps are indexed in UTC to avoid ambiguous or duplicated local timestamps around daylight-saving transitions. Calendar features are therefore based on UTC.
- The wind-and-solar-to-load ratio is not total renewable penetration. It excludes other renewable sources and should be interpreted only as a descriptive ratio.
- The load forecast published by the source is retained for descriptive comparison only; it is not included in the machine-learning feature set.
- Missing observations are not silently interpolated. Rows without the target or required lagged values are excluded from model fitting and evaluation.
- The holdout represents rolling one-step-ahead prediction, not a multi-step forecast from a single origin.

## Attribution

Open Power System Data. 2020. *Data Package Time series*. Version 2020-10-06. https://doi.org/10.25832/time_series/2020-10-06. Primary data from various sources; see the OPSD package documentation for source-level attribution.

The dataset is published under the Creative Commons Attribution (CC BY) license stated by the OPSD data platform. Review the source documentation and provide attribution when redistributing derived materials.
