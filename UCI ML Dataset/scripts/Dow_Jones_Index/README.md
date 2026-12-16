# Dow Jones Index

- **Analysis Type**: Time-Series Forecasting (ML + DL)
- **Target / Focus**: `percent_change_next_weeks_price`
- **Script**: `Dow_Jones_Index.py`
- **EDA Output**: `eda_Dow_Jones_Index.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Dow_Jones_Index.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Engineers lag and rolling-window features with chronological train/test splitting, comparing Ridge Regression, Random Forest, HistGradientBoosting, and MLP Neural Network using RMSE, MAE, MAPE, R², and Directional Accuracy.

## Usage

```bash
pip install -r ../../requirements.txt
python Dow_Jones_Index.py
```
