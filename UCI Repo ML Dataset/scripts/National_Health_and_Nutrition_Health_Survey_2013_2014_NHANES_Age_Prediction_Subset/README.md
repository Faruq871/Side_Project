# National Health and Nutrition Health Survey 2013-2014 (NHANES) Age Prediction Subset

- **Analysis Type**: Classification (ML + DL)
- **Target / Focus**: `age_group`
- **Script**: `National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset.py`
- **EDA Output**: `eda_National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Compares Logistic Regression, Random Forest, HistGradientBoosting, and MLP Neural Network with Stratified Cross-Validation, Accuracy, Weighted F1, ROC-AUC, Confusion Matrix, and Top 10 Feature Importance.

## Usage

```bash
pip install -r ../../requirements.txt
python National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset.py
```
