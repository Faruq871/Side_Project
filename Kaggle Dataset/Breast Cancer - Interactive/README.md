# Breast Cancer Dataset Explorer

An interactive Python application for exploring the Breast Cancer Wisconsin (Diagnostic) dataset. It provides dataset profiling, exploratory data analysis, statistical testing, binary classification, model comparison, feature importance, clustering, and dataset export.

## Dataset

Source: [Breast Cancer Dataset - Kaggle](https://www.kaggle.com/datasets/yasserh/breast-cancer-dataset)

The dataset contains numerical measurements extracted from digitized fine needle aspirate images of breast masses.

The target column is `diagnosis`:

- `M`: Malignant
- `B`: Benign

The application converts these labels into `Malignant` and `Benign`. `Malignant` is treated as the positive class during classification evaluation.

The `id` column is excluded from predictive features.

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

Run the application:

```bash
python main.py
```

The dataset is downloaded through KaggleHub when no local CSV file is available. A local CSV can also be placed in `data/raw/`.

## Available Functions

| Function | Description |
| --- | --- |
| Dataset Profiling | Inspect dimensions, data types, missing values, duplicates, and descriptive statistics. |
| Preprocessing | Configure missing-value handling, duplicate removal, outlier treatment, encoding, and scaling. |
| Exploratory Data Analysis | Examine diagnosis distribution, feature distributions, boxplots, and correlations. |
| Statistical Analysis | Apply Mann-Whitney U and Chi-Square tests with Benjamini-Hochberg p-value adjustment. |
| Classification | Train models to classify observations as benign or malignant. |
| Model Comparison | Compare Logistic Regression, SVM, KNN, Decision Tree, Random Forest, Extra Trees, and Gradient Boosting. |
| Feature Importance | Evaluate feature importance using permutation importance. |
| Unsupervised Clustering | Explore groups of observations using K-Means. |
| Dataset Export | Export the processed dataset as CSV or Excel. |

## Classification Evaluation

The classification workflow reports:

- Accuracy
- Malignant precision
- Malignant recall (sensitivity)
- Specificity
- F1-score
- ROC-AUC
- Cross-validation ROC-AUC

The model ranking criterion can be selected from malignant recall, F1-score, ROC-AUC, or accuracy.

## Output

Generated figures, statistical results, model comparison tables, feature importance results, clustering assignments, and trained models are saved in `outputs/`.

Processed datasets are saved in `data/processed/`.

Raw datasets are stored in `data/raw/`.

## Methodological Notes

- The identifier column is excluded from predictive features.
- The target is normalized to `Benign` and `Malignant`.
- `Malignant` is treated as the positive class.
- The classification workflow splits observations before fitting preprocessing transformations.
- Imputation, encoding, scaling, and optional outlier capping are fitted within the training pipeline.
- Cross-validation uses stratified folds.
- Permutation importance measures changes in model performance after feature shuffling. It does not establish causality.
- Clustering is exploratory and does not replace the original diagnosis labels.
- This project is intended for educational machine learning experiments and is not a medical diagnostic tool.
