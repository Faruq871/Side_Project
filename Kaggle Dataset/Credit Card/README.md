
# Credit Card Customer Segmentation

A Python project for analyzing credit card customer behavior and identifying customer segments using unsupervised learning.

## Dataset

Source: [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)

Dataset ID: `arjunbhasin2013/ccdata`

The dataset contains customer-level credit card usage information. Its features describe account balances, purchases, cash advances, payment behavior, transaction frequency, credit limits, and account tenure.

Common dataset features include:

| Feature | Description |
|---|---|
| `CUST_ID` | Customer identifier |
| `BALANCE` | Account balance |
| `BALANCE_FREQUENCY` | Frequency of balance updates |
| `PURCHASES` | Total purchase amount |
| `ONEOFF_PURCHASES` | One-time purchase amount |
| `INSTALLMENTS_PURCHASES` | Installment purchase amount |
| `CASH_ADVANCE` | Cash advance amount |
| `PURCHASES_FREQUENCY` | Purchase frequency |
| `ONEOFF_PURCHASES_FREQUENCY` | One-time purchase frequency |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | Installment purchase frequency |
| `CASH_ADVANCE_FREQUENCY` | Cash advance frequency |
| `CASH_ADVANCE_TRX` | Number of cash advance transactions |
| `PURCHASES_TRX` | Number of purchase transactions |
| `CREDIT_LIMIT` | Credit limit |
| `PAYMENTS` | Total payments |
| `MINIMUM_PAYMENTS` | Minimum payments |
| `PRC_FULL_PAYMENT` | Percentage of full payments |
| `TENURE` | Account tenure |

The program inspects the downloaded file and uses the numeric features available in it. `CUST_ID` is excluded from clustering.

## Features

The program provides dataset inspection, missing-value handling, duplicate removal, descriptive statistics, correlation analysis, feature distribution plots, feature selection, scaling, and optional logarithmic transformation.

Three clustering algorithms are available:

- K-Means with inertia and silhouette evaluation.
- Agglomerative Clustering with selectable linkage methods.
- DBSCAN with configurable `eps` and `min_samples`.

PCA is used to visualize cluster assignments in two dimensions. Cluster profiles summarize the original feature values for each group.

## Installation

```bash
pip install -r requirements.txt
```

For automatic dataset downloads, configure Kaggle access according to the KaggleHub documentation.

Alternatively, place the downloaded CSV file inside `data/raw/`.

## Usage

```bash
python main.py
```

Select an operation from the interactive menu. To perform segmentation, choose the clustering option, select the features, configure the preprocessing, and choose an algorithm.

## Output

Generated files are stored in `outputs/`.

| File | Description |
|---|---|
| `customer_segments.csv` | Customer records with assigned cluster labels |
| `cluster_profiles.csv` | Mean, median, and count statistics for each cluster |
| `cluster_sizes.csv` | Number of observations in each cluster |
| `kmeans_evaluation.csv` | K-Means inertia and silhouette scores |

Visualizations are saved in `outputs/figures/`.

## Limitations

Cluster assignments depend on feature selection, preprocessing, scaling, and algorithm parameters. A higher silhouette score does not automatically imply more useful business segments.

DBSCAN may classify observations as noise. PCA visualizations also reduce the original feature space to two dimensions, so some information is lost.

Cluster labels represent mathematical groupings rather than predefined customer categories. Business interpretations should be based on the resulting cluster profiles.
