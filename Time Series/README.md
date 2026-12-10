# Time Series Analysis and Forecasting

A collection of independent Python projects covering classical time series analysis, financial econometrics, multivariate forecasting, macroeconomics, biomedical signals,  weather analysis, time series classification, anomaly detection, and deep learning forecasting. Each project uses one primary dataset and contains its own `README.md`, `main.py`, and `requirements.txt`. Dataset files are downloaded by the project when possible; large raw datasets are not committed to this repository.

## Repository Structure

```text
Time-Series/
├── README.md
├── Classical-Time-Series/
├── Financial-Time-Series/
├── ...
└── 12. Deep-Learning-Forecasting/
```

## Getting Started

Choose a project and open its directory. Install that project's dependencies and run its entry point:

```bash
cd "Classical-Time-Series"
pip install -r requirements.txt
python main.py
```

Repeat the same process independently for another project. Dependencies are intentionally defined per project because the required libraries differ across statistical, machine learning, signal processing, and deep learning tasks.

Some datasets require an internet connection for the first download. Certain sources may also require registration, acceptance of terms, or an API key. Read the project's `README.md` before running its script.

## Notes on Reproducibility

- Each project uses one primary dataset; it does not combine unrelated benchmark datasets.
- Keep the original dataset split when the source provides an official train/test split.
- Use chronological splits for forecasting and time-dependent prediction tasks. Avoid random shuffling when it would introduce temporal leakage.
- For grouped observations, such as patients and machines use group-aware evaluation when appropriate.
- Record dataset versions, download dates, random seeds, model settings, and library versions when reporting results.
- Forecasting, classification, anomaly detection, and remaining-useful-life estimation require different evaluation protocols. Metrics should be interpreted in the context of each task.
- Dataset access conditions and licenses belong to their respective providers. Check the source terms before redistributing raw data.

## Scope

The collection is intended for practical study of time series methods using datasets from research repositories, government institutions, and domain-specific data providers. 
