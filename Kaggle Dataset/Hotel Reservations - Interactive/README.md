
# Hotel Reservations Dataset Explorer

An interactive Python application for exploring the Hotel Reservations Classification dataset. The application provides dataset profiling, exploratory data analysis, statistical testing, booking cancellation prediction, model comparison, booking segmentation, feature importance, and dataset export.

## Dataset

Source: [Hotel Reservations Classification Dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset)

The application uses `booking_status` as the classification target and excludes `Booking_ID` from predictive features.

## Project Structure

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
git clone https://github.com/Faruq871/Side_Project/tree/main/Kaggle%20Dataset
cd https://github.com/Faruq871/Side_Project/tree/main/Kaggle%20Dataset
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

The application provides an interactive menu for selecting analysis tasks and configuring preprocessing options.

## Available Functions

| Function | Description |
| --- | --- |
| Dataset Profiling | Inspect dimensions, data types, missing values, duplicates, and descriptive statistics. |
| Preprocessing | Configure missing-value handling, duplicate removal, outlier treatment, encoding, and scaling. |
| Exploratory Data Analysis | Generate distributions and correlation plots. |
| Statistical Analysis | Apply Mann-Whitney U and Chi-Square tests. |
| Cancellation Prediction | Train classification models to predict booking status. |
| Model Comparison | Compare Logistic Regression, Decision Tree, Random Forest, Extra Trees, and Gradient Boosting. |
| Booking Segmentation | Apply K-Means clustering to numerical booking features. |
| Feature Importance | Evaluate feature importance using permutation importance. |
| Dataset Export | Export processed data as CSV or Excel. |

## Output

Generated analysis results and model artifacts are stored in `outputs/`.

Processed datasets are stored in `data/processed/`.

Raw datasets are stored in `data/raw/`.

## Methodological Notes

- `Booking_ID` is excluded from predictive features.
- The classification pipeline fits preprocessing transformations using training data only.
- `Canceled` is treated as the positive class when calculating binary classification metrics.
- K-Means uses numerical features and standard scaling.
- Booking segmentation represents groups of reservations, not necessarily unique customers.
- Statistical associations and feature importance do not establish causation.
- Model performance depends on the selected preprocessing configuration and evaluation split.


