# Infrared Thermography Temperature

- **Analysis Type**: Regression (ML + DL)
- **Target / Focus**: `aveOralF`
- **Script**: `Infrared_Thermography_Temperature.py`
- **EDA Output**: `eda_Infrared_Thermography_Temperature.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Infrared_Thermography_Temperature.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Compares Ridge Regression, Random Forest, HistGradientBoosting, and MLP Neural Network with K-Fold Cross-Validation, RMSE, MAE, R², residual diagnostics, and Top 10 Feature Importance.

## Usage

```bash
pip install -r ../../requirements.txt
python Infrared_Thermography_Temperature.py
```
