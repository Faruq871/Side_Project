# Explore Stroke Prediction Kaggle Dataset

A Python repository for exploring stroke-related health records through statistical analysis, machine learning, class imbalance experiments, model calibration, feature selection, and neural networks.

## Dataset

Source: [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

The dataset contains 5,110 records and 12 columns.

- `id` — Record identifier.
- `gender` — Gender category.
- `age` — Age of the individual.
- `hypertension` — Hypertension indicator.
- `heart_disease` — Heart disease indicator.
- `ever_married` — Marital status.
- `work_type` — Work category.
- `Residence_type` — Residence category.
- `avg_glucose_level` — Average glucose level.
- `bmi` — Body mass index.
- `smoking_status` — Smoking status category.
- `stroke` — Target variable: 1 for stroke and 0 for no stroke.

## Repository Structure

- `data/raw/` — Original dataset.
- `data/processed/` — Cleaned data, model outputs, reports, and plots.
- `scripts/` — Python scripts for individual analysis stages.
- `requirements.txt` — Project dependencies.

## Installation

```bash
pip install -r requirements.txt
````

## **Data Loading**

Download the dataset through KaggleHub:

```
python scripts/00_load_data.py
```

## **Analysis Workflow**

Run individual scripts from the project root.

| Script                         | Description                                           |
| ------------------------------ | ----------------------------------------------------- |
| `01_data_inspection.py`        | Inspect dataset structure and data quality            |
| `02_data_cleaning.py`          | Clean records and standardize columns                 |
| `03_dataset_profile.py`        | Generate descriptive statistics                       |
| `04_exploratory_analysis.py`   | Explore numerical distributions and target prevalence |
| `05_categorical_analysis.py`   | Examine categorical features and stroke rates         |
| `06_statistical_analysis.py`   | Perform statistical hypothesis tests                  |
| `07_outlier_analysis.py`       | Inspect numerical outliers                            |
| `08_feature_selection.py`      | Evaluate features using L1 Logistic Regression        |
| `09_baseline_models.py`        | Establish classification baselines                    |
| `10_model_comparison.py`       | Compare models using stratified cross-validation      |
| `11_model_evaluation.py`       | Evaluate the selected model                           |
| `12_threshold_optimization.py` | Select a threshold using validation data              |
| `13_model_calibration.py`      | Examine probability calibration                       |
| `14_imbalance_handling.py`     | Compare class weighting and random oversampling       |
| `15_hyperparameter_tuning.py`  | Tune Random Forest hyperparameters                    |
| `16_pytorch_mlp.py`            | Train a multilayer perceptron                         |
| `17_model_interpretability.py` | Calculate permutation feature importance              |
| `18_error_analysis.py`         | Inspect false positives and false negatives           |
| `19_subgroup_analysis.py`      | Compare model performance across demographic groups   |

## **Machine Learning Methods**

The repository includes:

- Logistic Regression
- Support Vector Machine
- Decision Tree
- Random Forest
- Extra Trees
- PyTorch Multilayer Perceptron

Additional techniques include stratified cross-validation, L1 feature selection, random oversampling, class weighting, hyperparameter tuning, threshold optimization, probability calibration, and permutation importance.

## **Evaluation**

Metrics include accuracy, precision, recall, F1-score, ROC-AUC, Average Precision, confusion matrix, and calibration metrics.

The data is split into training, validation, and test sets using stratified sampling. The validation set is used for model selection and threshold optimization. The test set is reserved for final evaluation.

## **Notes**

Missing BMI values are imputed using the median within the training pipeline. The `Unknown` smoking status is retained as a separate category.

The target variable is highly imbalanced. Accuracy alone is not sufficient for evaluating model performance.

The dataset is intended for educational and research purposes. Model predictions must not be treated as medical diagnoses or clinical recommendations.

The original dataset is not included in this repository. Download it through KaggleHub before running the analysis scripts.

````

## 7. Execution order

Jalankan semuanya dari root repository, bukan dari dalam folder `scripts/`.

**Initial setup**

```bash
pip install -r requirements.txt
python scripts/00_load_data.py
python scripts/01_data_inspection.py
python scripts/02_data_cleaning.py
````

**Exploration and statistics**

```
python scripts/03_dataset_profile.py
python scripts/04_exploratory_analysis.py
python scripts/05_categorical_analysis.py
python scripts/06_statistical_analysis.py
python scripts/07_outlier_analysis.py
python scripts/08_feature_selection.py
```

**Model development**

```
python scripts/09_baseline_models.py
python scripts/10_model_comparison.py
python scripts/11_model_evaluation.py
python scripts/12_threshold_optimization.py
python scripts/13_model_calibration.py
python scripts/14_imbalance_handling.py
python scripts/15_hyperparameter_tuning.py
```

**Additional experiments**

```
python scripts/16_pytorch_mlp.py
python scripts/17_model_interpretability.py
python scripts/18_error_analysis.py
python scripts/19_subgroup_analysis.py
```
Repository #3 selesai

Berikutnya adalah **#4 — Hotel Reservations Classification Dataset**.
