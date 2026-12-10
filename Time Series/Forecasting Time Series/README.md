# Deep Learning Forecasting — M4 Hourly

A reproducible forecasting project using the **Hourly subset of the M4 Competition dataset**. The project trains global neural forecasting models across the 414 hourly series and evaluates their 48-step forecasts against the supplied M4 test targets.

## Dataset

The M4 Hourly subset contains 414 univariate hourly time series. Each training series contains between 700 and 960 observations, and the competition forecast horizon is 48 hours. The official M4 hourly seasonal period is 24 observations (one daily cycle).

- Dataset archive: [M4 Hourly Dataset — Monash Time Series Forecasting Repository on Zenodo](https://zenodo.org/records/4656589)
- Official competition data files: [M4-methods repository](https://github.com/Mcompetitions/M4-methods/tree/master/Dataset)
- Competition paper: Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). *The M4 Competition: 100,000 time series and 61 forecasting methods*. International Journal of Forecasting, 36(1), 54–74. https://doi.org/10.1016/j.ijforecast.2019.04.014
- Zenodo record license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The script downloads the official `Hourly-train.csv` and `Hourly-test.csv` files from the M4 competition repository into `data/raw/`. The Zenodo record is provided as the citable dataset archive. The CSV files are wide-form: one row per series, the first column is the series identifier, and the remaining columns contain observations. Empty cells at the end of training rows are padding and are removed during loading.

## Project structure

```text
12. Deep-Learning-Forecasting/
├── README.md
├── main.py
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       ├── Hourly-train.csv
│       └── Hourly-test.csv
└── outputs/
    ├── figures/
    │   ├── example_forecasts.png
    │   └── model_comparison.png
    ├── models/
    │   ├── gru.pt
    │   ├── lstm.pt
    │   ├── transformer.pt
    │   └── nbeats.pt
    ├── dataset_summary.csv
    ├── model_metrics.csv
    ├── forecast_predictions.csv
    ├── training_history.csv
    └── run_summary.json
```

The output model files depend on the model selection used for the run; the tree above lists all possible model files.

## Methods

### Forecasting setup

- Input context: 168 hourly observations (one week) by default.
- Forecast horizon: 48 observations (the official M4 Hourly horizon).
- Seasonal naive baseline: repeats the last 24-hour pattern for two days.
- Global learning: model weights are shared across all selected series, while each input remains univariate.
- Scaling: each training window is normalized using the mean and standard deviation of its input context only. The same context statistics are used to scale its target, then forecasts are transformed back to the original scale.
- Validation: the final 48 observations of each training series are held out for model selection. The final model is then refitted on all available training observations using the selected epoch count.
- Test: the supplied M4 48-step test targets are used once for final evaluation.

### Models

`main.py` includes four selectable global forecasting architectures:

- **GRU** — recurrent encoder with a 48-step prediction head.
- **LSTM** — recurrent encoder with a 48-step prediction head.
- **Transformer** — Transformer encoder with learned positional embeddings.
- **N-BEATS-style model** — stacked fully connected backcast/forecast blocks.

The default run trains GRU to keep the first experiment manageable. Use `--models gru,lstm,transformer,nbeats` to compare all included architectures. These are educational implementations of the named model families, not claims of exact reproduction of every published paper configuration.

### Evaluation

The project reports the unweighted average of per-series:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- sMAPE (symmetric Mean Absolute Percentage Error)
- MASE (Mean Absolute Scaled Error, scaled by the 24-step seasonal-naive error on the training history)

Metrics are first calculated separately for each series, then averaged across series. This prevents high-magnitude series from dominating the aggregate results. The project does not report the official M4 Overall Weighted Average (OWA), because reproducing OWA requires the official Naive2 reference forecasts and their corresponding aggregate scores.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run

Run the default GRU experiment on all 414 series:

```bash
python main.py
```

Run all included architectures:

```bash
python main.py --models gru,lstm,transformer,nbeats
```

Run a smaller smoke experiment:

```bash
python main.py --quick
```

Change the input context, training duration, or batch size:

```bash
python main.py --context 336 --epochs 30 --batch-size 128
```

Use a specific device:

```bash
python main.py --device cpu
```

Force the source CSV files to be downloaded again:

```bash
python main.py --refresh
```

## Outputs

- `dataset_summary.csv` — length and descriptive statistics for each training series.
- `model_metrics.csv` — test metrics for the seasonal-naive baseline and selected neural models.
- `forecast_predictions.csv` — actual and predicted values for each series and horizon step.
- `training_history.csv` — training loss and validation MAE per epoch.
- `run_summary.json` — experiment configuration and selected epoch counts.
- `figures/` — example forecasts and metric comparison plot.
- `models/` — PyTorch model checkpoints.

## Reproducibility notes

The M4 hourly CSV files do not provide a common calendar origin for every series, so the project uses ordered observation indices rather than inventing timestamps. `--quick` is intended only to verify the pipeline; its reduced sample and training settings should not be used for a final model comparison. Record the package versions, command-line arguments, and downloaded source files when reporting results.

## References

1. Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting*, 36(1), 54–74. https://doi.org/10.1016/j.ijforecast.2019.04.014
2. Godahewa, R., Bergmeir, C., Webb, G., Hyndman, R., & Montero-Manso, P. (2021). M4 Hourly Dataset. Monash Time Series Forecasting Repository. https://doi.org/10.5281/zenodo.4656589
