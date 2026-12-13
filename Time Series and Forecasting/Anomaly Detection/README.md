# Anomaly Detection — Server Machine Dataset (SMD)

## Overview

This project studies multivariate time-series anomaly detection using the Server Machine Dataset (SMD), released with the OmniAnomaly research repository. SMD contains telemetry from 28 server-machine entities. Each entity is represented by 38 metrics, with separate training, test, and point-wise test-label files. The dataset was collected over approximately five weeks; the original repository recommends training and evaluating each machine subset separately.

**Primary source:** [NetManAIOps/OmniAnomaly — ServerMachineDataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)  
**Research paper:** Su et al., *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network*, KDD 2019.  
**Repository license:** MIT (see the original repository for the applicable license and attribution terms).

## Project objectives

The goal is to learn normal multivariate behavior from the training portion and identify unusual observations in the labeled test portion. The implementation compares two unsupervised approaches:

- **Isolation Forest:** isolates observations that are easier to separate from the normal reference distribution.
- **PCA reconstruction error:** learns a low-dimensional representation of normal observations and uses reconstruction error as an anomaly score.
- **LSTM autoencoder (optional):** learns normal temporal windows and uses sequence reconstruction error as an anomaly score. Enable it with `--include-lstm`; PyTorch is intentionally an optional dependency because its installation can be large.

The project also examines threshold sensitivity, class imbalance, and the difference between ranking metrics and threshold-dependent metrics.

## Dataset layout

The script downloads the selected machine's three original files into this structure:

```text
data/
└── raw/
    └── ServerMachineDataset/
        ├── train/
        │   └── machine-1-1.txt
        ├── test/
        │   └── machine-1-1.txt
        └── test_label/
            └── machine-1-1.txt
```

Each data row contains 38 comma-separated metric values. The label file contains one binary label per test time step (`0` for normal and `1` for anomaly). The files do not include human-readable timestamps; the row order is the temporal order.

By default, the script uses `machine-1-1` as a manageable representative entity. Use `--all-machines` to download and process all 28 entities independently. Do not concatenate different machines into one series: each machine has its own operating profile and should be modeled separately, as described by the original repository.

## Methodology

1. Download the training, test, and test-label files from the original OmniAnomaly repository.
2. Validate the number of variables, finite values, and alignment between test rows and labels.
3. Split the training data chronologically. The earlier portion is used to fit the scaler and unsupervised models; the final portion is reserved for threshold calibration.
4. Fit a `RobustScaler`, Isolation Forest, and PCA using only the fitting portion of training data.
5. Optionally train an LSTM autoencoder on overlapping windows from the fitting portion of training data.
6. Estimate each model's anomaly threshold from the selected quantile of its calibration scores. Test labels are **not** used to select the threshold.
7. Score the test data and evaluate the resulting predictions against the supplied point-wise labels.

The default threshold quantile is 0.995. This is a practical calibration choice, not a value guaranteed to be optimal. Inspect `threshold_sensitivity.csv` to understand how the results change at other training-calibrated quantiles.

## Evaluation

The project reports precision, recall, F1-score, accuracy, balanced accuracy, ROC-AUC, average precision, and confusion-matrix counts. Because anomalies are uncommon, accuracy alone is not an adequate measure. ROC-AUC and average precision assess score ranking, while precision, recall, and F1 depend on the training-calibrated threshold.

No test-label-based threshold optimization or point-adjustment is applied. This avoids reporting an optimistic threshold selected using the evaluation labels.

## Installation

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

To use the optional LSTM autoencoder, install a compatible PyTorch build for your system: [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Usage

Run the default entity:

```bash
python main.py
```

Process all 28 entities separately:

```bash
python main.py --all-machines
```

Choose a different entity:

```bash
python main.py --machine machine-2-3
```

Enable the LSTM autoencoder (requires PyTorch):

```bash
python main.py --include-lstm --window-size 100 --lstm-epochs 5
```

Change the calibration quantile and forest size:

```bash
python main.py --threshold-quantile 0.999 --n-estimators 300
```

Refresh downloaded files:

```bash
python main.py --refresh
```

Skip figure generation:

```bash
python main.py --no-plots
```

## Outputs

```text
outputs/
├── figures/
│   ├── machine-1-1_sensor_and_labels.png
│   ├── machine-1-1_isolationforest_scores.png
│   └── machine-1-1_pca_scores.png
├── predictions/
│   └── machine-1-1_predictions.csv
├── models/
│   └── machine-1-1_lstm_autoencoder.pt  # when --include-lstm is enabled
├── model_metrics.csv
├── threshold_sensitivity.csv
└── run_summary.json
```

The prediction file contains the time-step index, test label, anomaly scores, and binary predictions from both models. The metrics and prediction files are regenerated when the script is run.

## Notes and limitations

- The default run handles one entity to keep the first experiment lightweight. The full SMD benchmark is available through `--all-machines`.
- The training portion is treated as the normal reference set, following the standard unsupervised anomaly-detection setup. If the training data contain anomalies, the calibration threshold may be distorted.
- The threshold is estimated from a chronological holdout within training data; this assumes that the calibration segment is representative of normal operation.
- Isolation Forest and PCA are lightweight baselines. The optional LSTM autoencoder is a separate educational model; this implementation does not reproduce OmniAnomaly's stochastic recurrent VAE architecture.
- The data source does not provide wall-clock timestamps in these files, so plots use sequential time-step indices.
- An anomaly flag indicates an unusual observation under this model; it is not, by itself, proof of a server failure or root cause.
