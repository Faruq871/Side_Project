# Travel Reviews

- **Analysis Type**: Clustering & PCA
- **Target / Focus**: Unsupervised
- **Script**: `Travel_Reviews.py`
- **EDA Output**: `eda_Travel_Reviews.png`

## Pipeline

1. **Data Loading**: Fetches the dataset directly using `ucimlrepo.fetch_ucirepo`.
2. **Exploratory Data Analysis (EDA)**: Summarizes data types, descriptive statistics, skewness, missing values, duplicates, target/cluster distributions, and saves `eda_Travel_Reviews.png`.
3. **Preprocessing**: Cleans missing-value placeholders, strips whitespace, removes empty/identifier columns and duplicates, applies imputation, scaling, encoding, and task-appropriate splitting.
4. **Modeling & Analysis**: Finds optimal cluster count via Silhouette Score, compares K-Means and Agglomerative Clustering, profiles cluster means, and projects clusters onto 2D PCA.

## Usage

```bash
pip install -r ../../requirements.txt
python Travel_Reviews.py
```
