# Adult Income Classification

A Python project for exploratory data analysis and income classification using the Adult dataset from the UCI Machine Learning Repository.

## Dataset

**Source:** [UCI Machine Learning Repository - Adult](https://archive.ics.uci.edu/dataset/2/adult)

**Dataset ID:** 2

The Adult dataset contains census-related information used to predict whether an individual's annual income exceeds $50,000.

The dataset contains approximately 48,842 observations, 14 input attributes, and one target variable in its commonly distributed version.

The target variable is `income`, with two classes:

- `<=50K`: Income is at most $50,000.
- `>50K`: Income exceeds $50,000.

## Attributes

| Attribute | Description |
|---|---|
| age | Age of the individual |
| workclass | Employment category |
| fnlwgt | Final sampling weight |
| education | Highest education level |
| education-num | Numerical education level |
| marital-status | Marital status |
| occupation | Type of occupation |
| relationship | Family relationship |
| race | Recorded race category |
| sex | Recorded sex category |
| capital-gain | Capital gains |
| capital-loss | Capital losses |
| hours-per-week | Weekly working hours |
| native-country | Country of origin |
| income | Income classification target |

The dataset includes categorical and numerical attributes. Some categorical fields contain `?` values representing missing or unknown information.

## Features

The interactive command-line program supports:

- Downloading the dataset directly from UCI.
- Loading local CSV and Excel files.
- Inspecting data types, distributions, missing values, and duplicates.
- Cleaning whitespace, missing-value markers, and duplicate records.
- Exploratory data analysis and visualization.
- Selecting the target variable.
- Training and comparing classification algorithms.
- Evaluating predictions using classification metrics.
- Exporting processed data, predictions, plots, and trained models.

## Algorithms

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification baseline |
| Decision Tree | Rule-based classification |
| Random Forest | Bootstrap-based tree ensemble |
| Extra Trees | Randomized tree ensemble |

## Preprocessing

Numerical features are processed using median imputation and standardization.

Categorical features are processed using most-frequent-value imputation and One-Hot Encoding.

All preprocessing operations are included in Scikit-learn pipelines to prevent data leakage between training and testing data.

The program also supports optional class weighting to account for differences in class frequencies.

## Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC for binary classification
- Confusion Matrix
- Stratified Cross-Validation

Weighted Precision, Recall, and F1-score are used for the main model comparison.

The selected model is determined by its weighted F1-score on the held-out test set.

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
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

Choose one of the available dataset sources:

1. Download from the UCI Machine Learning Repository.
2. Load a local CSV or Excel file from `data/raw/`.

The program automatically detects the `income` target column when available. Otherwise, the user can select the target manually.

## Output

Generated files are stored in `outputs/`.

| File | Description |
|---|---|
| income_distribution.png | Target class distribution |
| numerical_distributions.png | Numerical feature distributions |
| correlation_matrix.png | Numerical feature correlations |
| *_income_distribution.png | Categorical feature relationships |
| confusion_matrix_*.png | Model confusion matrices |
| roc_curve_*.png | ROC curves |
| predictions_*.csv | Actual and predicted classes |
| model_comparison.csv | Model evaluation results |
| best_model.joblib | Selected trained model pipeline |

Processed datasets are stored in `data/processed/`.

## Limitations

The Adult dataset represents historical census-related information and may not reflect current income distributions or labor market conditions.

The target variable represents an income category rather than an exact income amount.

The dataset includes demographic attributes such as race and sex. Predictions may reflect historical disparities and biases present in the source data. Model performance should therefore be examined across relevant demographic groups before considering real-world applications.

The dataset supports predictive analysis, not causal conclusions about income.

## License and Attribution

Refer to the [UCI Adult dataset page](https://archive.ics.uci.edu/dataset/2/adult) for dataset citation, licensing, and usage requirements.
