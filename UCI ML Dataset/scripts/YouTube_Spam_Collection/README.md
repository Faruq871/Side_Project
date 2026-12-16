# YouTube Spam Collection

- **Analysis Type**: NLP Text Classification (ML + DL)
- **Target / Focus**: `CLASS`
- **Script**: `YouTube_Spam_Collection.py`
- **EDA Output**: `eda_YouTube_Spam_Collection.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_YouTube_Spam_Collection.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Applies TF-IDF n-gram vectorization and compares Multinomial Naive Bayes, Logistic Regression, Random Forest, and MLP Neural Network using Accuracy, Weighted F1, ROC-AUC, and Confusion Matrix.

## Usage

```bash
pip install -r ../../requirements.txt
python YouTube_Spam_Collection.py
```
