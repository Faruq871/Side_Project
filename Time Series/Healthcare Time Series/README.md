# Healthcare Time Series: MIT-BIH Arrhythmia Database

This project studies electrocardiogram (ECG) signals from the MIT-BIH Arrhythmia Database. It extracts annotated heartbeats, groups beat annotations into five AAMI-style classes, and trains a machine-learning classifier to recognize beat morphology.

## Dataset

The MIT-BIH Arrhythmia Database contains 48 approximately 30-minute, two-channel ambulatory ECG recordings from 47 subjects. The signals were digitized at 360 samples per second per channel, and the database includes approximately 110,000 expert-reviewed beat annotations. Records 201 and 202 belong to the same subject and must remain in the same data partition when evaluating subject-independent performance.

The project uses the official PhysioNet version 1.0.0 release:

- Dataset: https://physionet.org/content/mitdb/1.0.0/
- DOI: https://doi.org/10.13026/C2F305
- Original paper: Moody and Mark (2001), *The Impact of the MIT-BIH Arrhythmia Database*, IEEE Engineering in Medicine and Biology Magazine, 20(3), 45–50.

The data is downloaded from PhysioNet when `main.py` is run. The raw dataset is not included in this repository.

## Project Objectives

The project explores ECG waveform morphology, beat-level annotations, class imbalance, and record-independent evaluation. The primary task is five-class heartbeat classification rather than patient diagnosis or long-horizon forecasting.

## Beat Classes

The annotation symbols are mapped into five AAMI-style groups for this project:

| Class | Included annotation symbols | Description |
|---|---|---|
| `N` | `N`, `L`, `R`, `e`, `j` | Non-ectopic beat |
| `S` | `A`, `a`, `J`, `S` | Supraventricular ectopic beat |
| `V` | `V`, `E` | Ventricular ectopic beat |
| `F` | `F` | Fusion beat |
| `Q` | `/`, `f`, `Q` | Unknown or paced beat |

Annotations that are not mapped to one of these beat groups, such as rhythm and signal-quality markers, are not used as beat labels. The grouping is an explicit modeling choice and should be reported when comparing results with other studies.

## Methodology

1. Download the selected WFDB signal, header, and `atr` annotation files from PhysioNet.
2. Read the ECG signal and expert-reviewed beat locations.
3. Select the `MLII` channel when available; otherwise use the first recorded channel.
4. Optionally apply a third-order, zero-phase Butterworth bandpass filter from 0.5 to 40 Hz.
5. Extract a fixed beat window from 0.20 seconds before to 0.40 seconds after each annotated beat location. At 360 Hz, the default window contains 216 samples.
6. Center and scale each beat window to emphasize waveform morphology.
7. Split the data using `StratifiedGroupKFold`, grouping beats by record. Records `201` and `202` are grouped together because they belong to the same subject.
8. Fit a majority-class baseline and a class-weighted Random Forest classifier.
9. Evaluate the held-out records with accuracy, balanced accuracy, macro F1, per-class precision and recall, and a confusion matrix.

The default training run caps each class at 3,000 beats in the training partition to keep Random Forest fitting manageable. The held-out test partition is not downsampled.

## Project Structure

```text
07. Healthcare-Time-Series/
│
├── README.md
├── main.py
├── requirements.txt
├── .gitignore
│
├── data/
│   └── raw/
│       ├── 100.hea
│       ├── 100.dat
│       ├── 100.atr
│       └── ...
│
└── outputs/
    ├── figures/
    ├── record_summary.csv
    ├── beat_class_distribution.csv
    ├── classification_report.csv
    ├── confusion_matrix.csv
    ├── model_metrics.json
    ├── test_predictions.csv
    └── ecg_beat_random_forest.joblib
```

The `data/raw/` and `outputs/` directories are populated automatically when the script runs.

## Installation

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

## Usage

Run the complete project using all 48 records:

```bash
python main.py
```

Download the selected records again:

```bash
python main.py --refresh
```

Run a smaller experiment with selected records:

```bash
python main.py --records 100 101 103 105 106 108 109 111
```

Keep all training beats instead of applying the per-class cap:

```bash
python main.py --max-per-class 0
```

Use a different held-out fold:

```bash
python main.py --test-fold 2
```

Skip the ECG bandpass filter:

```bash
python main.py --no-filter
```

The script needs an internet connection for the first download. Later runs reuse the local WFDB files unless `--refresh` is specified.

## Outputs

| Output | Description |
|---|---|
| `record_summary.csv` | Duration, channel count, sampling rate, and extracted beats per record |
| `beat_class_distribution.csv` | Beat counts and proportions for each class |
| `classification_report.csv` | Per-class precision, recall, F1, and support |
| `confusion_matrix.csv` | Held-out confusion matrix counts |
| `model_metrics.json` | Baseline and Random Forest evaluation metrics |
| `test_predictions.csv` | True and predicted labels for held-out beats |
| `ecg_beat_random_forest.joblib` | Trained Random Forest model |
| `figures/` | ECG trace, class distribution, beat morphology, and confusion matrix plots |

## Evaluation Notes and Limitations

- Beats from the same recording are not randomly scattered between training and test sets. The grouped split reduces the leakage that can occur when neighboring beats from one recording appear in both partitions.
- Records `201` and `202` are kept together because PhysioNet identifies them as recordings from the same subject. The other record IDs are treated as separate subject groups.
- The database intentionally includes recordings selected to represent less common, clinically important arrhythmias. Its pooled class proportions are not estimates of arrhythmia prevalence in a general population.
- Beat annotations are used as reference locations. This experiment therefore evaluates classification around provided beat locations; it does not evaluate an end-to-end QRS detector.
- The default split is one selected fold, not a complete cross-validation report. Results can vary by fold and random seed.
- A single selected channel may not have the same lead configuration across every recording. The selected lead is recorded in `record_summary.csv`.
- Per-beat normalization and the five-class mapping are modeling decisions. They may differ from other published preprocessing protocols.
- This project is for education and research. It is not a medical device and must not be used for diagnosis, treatment, or clinical decision-making.

## References

1. Moody, G. B., and Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50. https://doi.org/10.1109/51.932724
2. Moody, G. B., and Mark, R. G. (2005). MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305
3. WFDB Python documentation: https://wfdb.readthedocs.io/
