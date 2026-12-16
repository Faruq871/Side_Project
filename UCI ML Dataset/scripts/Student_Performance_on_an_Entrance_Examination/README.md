# Student Performance on an Entrance Examination

- **Analysis Type**: Classification (ML + DL)
- **Target / Focus**: `Performance`
- **Script**: `Student_Performance_on_an_Entrance_Examination.py`
- **EDA Output**: `eda_Student_Performance_on_an_Entrance_Examination.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Student_Performance_on_an_Entrance_Examination.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Compares Logistic Regression, Random Forest, HistGradientBoosting, and MLP Neural Network with Stratified Cross-Validation, Accuracy, Weighted F1, ROC-AUC, Confusion Matrix, and Top 10 Feature Importance.

## Usage

```bash
pip install -r ../../requirements.txt
python Student_Performance_on_an_Entrance_Examination.py
```
