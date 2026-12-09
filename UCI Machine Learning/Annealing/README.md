# Annealing

A Python project for exploratory data analysis and multiclass classification using the Annealing dataset from the UCI Machine Learning Repository.

## Dataset

The Annealing dataset contains steel annealing data. It describes material characteristics and manufacturing-related attributes used to classify the resulting steel products.

| Property | Value |
|---|---|
| Dataset ID | 3 |
| Instances | 798 |
| Features | 38 |
| Target | `class` |
| Task | Multiclass Classification |
| Data Types | Categorical, Integer, Continuous |
| Missing Values | Yes |

Source: https://archive.ics.uci.edu/dataset/3/annealing

## Project Structure

```text
003-Annealing/
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Data Retrieval

The project retrieves the dataset using the `ucimlrepo` package.

```python
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=3)

X = dataset.data.features
y = dataset.data.targets

df = pd.concat([X, y], axis=1)
```

The original dataset is saved as `data/raw/annealing.csv`. Variable descriptions and metadata returned by UCI are saved separately as `data/raw/annealing_variables.csv`.

The application also supports local CSV and Excel files stored in `data/raw/`.

## Features

The command-line application provides the following operations:

- Load the dataset from UCI or a local file.
- Inspect dimensions, data types, missing values, duplicates, and descriptive statistics.
- Review UCI variable definitions when the dataset is retrieved from UCI.
- Clean whitespace, selected missing-value markers, and duplicate records.
- Explore target distribution, numerical distributions, correlations, and categorical features.
- Train and compare multiclass classification models.
- Evaluate model performance using multiple classification metrics.
- Perform stratified cross-validation.
- Export processed data, predictions, evaluation results, and trained models.

## Models

| Model | Description |
|---|---|
| Dummy Classifier | Baseline using the most frequent class |
| Logistic Regression | Linear classification model |
| Decision Tree | Rule-based classification model |
| Random Forest | Ensemble of decision trees |
| Extra Trees | Randomized tree ensemble |

The selected model is the one with the highest macro F1-score on the held-out test set.

## Preprocessing

Numerical features are processed using median imputation and standardization.

Categorical features are processed using most-frequent-value imputation and one-hot encoding. Unknown categories are handled through `OneHotEncoder(handle_unknown="ignore")`.

Preprocessing is included inside each model pipeline. This ensures that imputation, scaling, and encoding are fitted using training data rather than the test partition.

The `-` value is preserved as a category. It is not automatically converted into a missing value.

## Evaluation

The project reports:

- Accuracy
- Balanced accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Classification report
- Confusion matrix
- Stratified cross-validation results

Macro-averaged metrics assign equal importance to each class. This is useful when the target classes have different sample sizes.

The Dummy Classifier provides a baseline for comparison. A more complex model should not be considered useful merely because it achieves a high accuracy score.

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python main.py
```

Select an operation from the interactive menu. Choose the UCI loading option to retrieve the original dataset, or place a CSV or Excel file inside `data/raw/` to load it locally.

## Outputs

Generated files are stored in `outputs/`.

| File | Description |
|---|---|
| `target_distribution.png` | Target class distribution |
| `class_distribution.csv` | Number of samples per class |
| `class_proportions.csv` | Percentage of samples per class |
| `numerical_distributions.png` | Numerical feature distributions |
| `correlation_matrix.png` | Numerical feature correlation matrix |
| `model_comparison.csv` | Comparison of classification models |
| `cross_validation.csv` | Cross-validation summary |
| `confusion_matrix.png` | Confusion matrix of the selected model |
| `test_predictions.csv` | Actual and predicted test labels |
| `best_model.joblib` | Saved preprocessing and classification pipeline |

Retrieved data and variable definitions are stored in `data/raw/`. Cleaned and exported datasets are stored in `data/processed/`.

## Notes

The dataset is relatively small, so performance can vary depending on the train-test split. Cross-validation provides an additional estimate of model performance, but it does not eliminate uncertainty.

The selected model is chosen using the held-out test score. For rigorous model selection, hyperparameter tuning and nested cross-validation would be appropriate extensions.

## References

UCI Machine Learning Repository. *Annealing*. https://doi.org/10.24432/C5RW2F

Dataset licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).
