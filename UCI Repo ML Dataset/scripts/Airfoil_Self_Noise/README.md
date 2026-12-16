# Airfoil Self-Noise

- **Analysis Type**: Regression (ML + DL)
- **Target / Focus**: `scaled-sound-pressure`
- **Script**: `Airfoil_Self_Noise.py`
- **EDA Output**: `eda_Airfoil_Self_Noise.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Airfoil_Self_Noise.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Compares Ridge Regression, Random Forest, HistGradientBoosting, and MLP Neural Network with K-Fold Cross-Validation, RMSE, MAE, R², residual diagnostics, and Top 10 Feature Importance.

## Usage

```bash
pip install -r ../../requirements.txt
python Airfoil_Self_Noise.py
```
