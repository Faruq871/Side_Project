# AIDS Clinical Trials Group Study 175

- **Analysis Type**: Classification (ML + DL)
- **Target / Focus**: `cid`
- **Script**: `AIDS_Clinical_Trials_Group_Study_175.py`
- **EDA Output**: `eda_AIDS_Clinical_Trials_Group_Study_175.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_AIDS_Clinical_Trials_Group_Study_175.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Compares Logistic Regression, Random Forest, HistGradientBoosting, and MLP Neural Network with Stratified Cross-Validation, Accuracy, Weighted F1, ROC-AUC, Confusion Matrix, and Top 10 Feature Importance.

## Usage

```bash
pip install -r ../../requirements.txt
python AIDS_Clinical_Trials_Group_Study_175.py
```
