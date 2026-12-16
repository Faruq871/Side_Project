# Sales Transactions Weekly

- **Analysis Type**: Time-Series Forecasting (ML + DL)
- **Target / Focus**: `W51`
- **Script**: `Sales_Transactions_Weekly.py`
- **EDA Output**: `eda_Sales_Transactions_Weekly.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Sales_Transactions_Weekly.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Engineers lag and rolling-window features with chronological train/test splitting, comparing Ridge Regression, Random Forest, HistGradientBoosting, and MLP Neural Network using RMSE, MAE, MAPE, R², and Directional Accuracy.

## Usage

```bash
pip install -r ../../requirements.txt
python Sales_Transactions_Weekly.py
```
