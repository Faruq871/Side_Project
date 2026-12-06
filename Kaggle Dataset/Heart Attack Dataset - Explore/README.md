# Explore Heart Attack Kaggle Dataset

A sequential Python project for exploring a small tabular cardiovascular dataset through data analysis, statistical methods, machine learning, and deep learning.

The repository is organized as independent scripts. Each numbered file represents one stage and can be run separately after its required input files have been created.

## Dataset

Source: [Heart Attack Analysis and Prediction Dataset](https://www.kaggle.com/datasets/sonialikhan/heart-attack-analysis-and-prediction-dataset).

The commonly distributed file contains 303 observations and 14 columns: 13 input features and the `output` target. Variables include age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, ECG results, maximum heart rate, exercise-induced angina, ST depression, ST slope, major vessels, and thalassemia encoding.

The target is a binary label in the source dataset. Do not interpret it as a prospective prediction of a future heart attack without verifying the original cohort, outcome definition, and sampling process.

## Requirements

Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

KaggleHub may require Kaggle authentication or acceptance of the dataset's terms before downloading.

## Repository Structure

```text
Explore Heart Attack Kaggle Dataset/
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
│   ├── 00_load_data.py
│   ├── 01_data_inspection.py
│   ├── 02_data_cleaning.py
│   ├── 03_data_dictionary.py
│   ├── 04_exploratory_analysis.py
│   ├── 05_correlation_analysis.py
│   ├── 06_statistical_analysis.py
│   ├── 07_group_comparisons.py
│   ├── 08_outlier_analysis.py
│   ├── 09_feature_engineering.py
│   ├── 10_feature_selection.py
│   ├── 11_baseline_classification.py
│   ├── 12_model_comparison.py
│   ├── 13_model_evaluation.py
│   ├── 14_hyperparameter_tuning.py
│   ├── 15_class_imbalance.py
│   ├── 16_deep_learning_pytorch.py
│   ├── 17_model_interpretability.py
│   └── 18_unsupervised_learning.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Workflow

Start by downloading and inspecting the dataset:

```bash
python scripts/00_load_data.py
python scripts/01_data_inspection.py
python scripts/02_data_cleaning.py
python scripts/03_data_dictionary.py
```

Run exploratory and statistical analyses as needed:

```bash
python scripts/04_exploratory_analysis.py
python scripts/05_correlation_analysis.py
python scripts/06_statistical_analysis.py
python scripts/07_group_comparisons.py
python scripts/08_outlier_analysis.py
python scripts/09_feature_engineering.py
python scripts/10_feature_selection.py
```

Run predictive and unsupervised modeling:

```bash
python scripts/11_baseline_classification.py
python scripts/12_model_comparison.py
python scripts/13_model_evaluation.py
python scripts/14_hyperparameter_tuning.py
python scripts/15_class_imbalance.py
python scripts/16_deep_learning_pytorch.py
python scripts/17_model_interpretability.py
python scripts/18_unsupervised_learning.py
```

The visualization sections are optional and can be commented out when plots are not needed. Some scripts are independent after the cleaned dataset has been generated; the numbered order is a recommended workflow rather than a requirement to execute every file.

## Analysis Scope

The scripts cover dataset inspection, descriptive statistics, distributions, correlations, hypothesis testing, group comparisons, outlier inspection, feature engineering, feature selection, baseline models, model comparison, evaluation, hyperparameter tuning, class imbalance, a PyTorch multilayer perceptron, permutation importance, PCA, and clustering.

## Important Limitations

This dataset is small (commonly 303 rows), so estimates can vary substantially across train/test splits. Cross-validation and simple baselines are important. Deep learning is included as an educational comparison, not because it is expected to outperform classical models on this dataset.

The `output` variable is a source-provided label. This dataset is not a prospective clinical cohort and does not provide the temporal information needed to establish future heart attack prediction. Results are educational and must not be used for medical diagnosis, screening, or treatment decisions.

Some encoded columns are categorical even though they are stored as integers. Treating all variables as continuous can be inappropriate; consider categorical encoding and sensitivity analyses when building models.

## License

Review the dataset's license and terms on its Kaggle page before redistributing the data or derived files. This repository excludes downloaded data from Git.
