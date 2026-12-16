# Estimation of Obesity Levels Based On Eating Habits and Physical Condition

- **Analysis Type**: Classification (ML + DL)
- **Target / Focus**: `NObeyesdad`
- **Script**: `Estimation_of_Obesity_Levels_Based_On_Eating_Habits_and_Physical_Condition.py`
- **EDA Output**: `eda_Estimation_of_Obesity_Levels_Based_On_Eating_Habits_and_Physical_Condition.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Estimation_of_Obesity_Levels_Based_On_Eating_Habits_and_Physical_Condition.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Compares Logistic Regression, Random Forest, HistGradientBoosting, and MLP Neural Network with Stratified Cross-Validation, Accuracy, Weighted F1, ROC-AUC, Confusion Matrix, and Top 10 Feature Importance.

## Usage

```bash
pip install -r ../../requirements.txt
python Estimation_of_Obesity_Levels_Based_On_Eating_Habits_and_Physical_Condition.py
```
