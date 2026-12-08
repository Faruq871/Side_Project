
# Mall Customer Segmentation

A Python application for exploring customer characteristics and identifying customer segments using unsupervised machine learning.

## Dataset

Source: [Customer Segmentation Tutorial - Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

Dataset ID: `vjchoudhary7/customer-segmentation-tutorial-in-python`

The dataset contains 200 mall customers and five attributes:

| Column | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands of dollars |
| Spending Score (1-100) | Mall-assigned spending behavior score |

The spending score is provided by the mall. It is not a direct measurement of transaction value or an independently observed spending amount.

## Features

**Dataset inspection** displays data types, missing values, duplicate records, descriptive statistics, and gender distribution.

**Exploratory data analysis** generates distributions, scatter plots, and a correlation matrix.

**Feature selection** allows users to choose income and spending score, add age, or include gender as an encoded categorical feature.

**K-Means clustering** groups customers using a user-defined number of clusters.

**Agglomerative clustering** applies hierarchical clustering with Ward, complete, or average linkage.

**DBSCAN clustering** identifies density-based groups and potential noise observations.

**Cluster evaluation** compares K-Means cluster counts using inertia and Silhouette Score.

**Cluster profiling** summarizes customer age, income, spending score, and gender distribution within each group.

**PCA visualization** projects selected features into two dimensions when the clustering uses more than two features.

## Project Structure

```text
Mall-Customer-Segmentation/
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── figures/
│   └── kmeans_evaluation.csv
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

KaggleHub downloads the dataset automatically. Configure Kaggle authentication if required by your environment.

## Usage

Run the application:

```bash
python main.py
```

The application provides an interactive command-line menu. Select the analysis or clustering method and follow the prompts.

A local CSV or Excel dataset can also be placed in `data/raw/`.

## Methodology

The `CustomerID` column is excluded from clustering because it is an identifier rather than a meaningful customer attribute.

Numerical features are standardized using `StandardScaler` before distance-based clustering. Gender is optional and is encoded using one-hot encoding when selected.

K-Means cluster counts are compared using the Elbow Method and Silhouette Score. Agglomerative Clustering and DBSCAN provide alternative clustering approaches.

PCA is used for visualization only when the selected feature set has more than two dimensions. The clustering model itself uses the selected standardized features, not the two-dimensional PCA projection.

## Evaluation

Inertia measures the within-cluster sum of squared distances and is used in the Elbow Method for K-Means.

The Silhouette Score evaluates how well observations fit within their assigned clusters compared with other clusters. A higher score generally indicates better separation, but it should not be treated as proof that the segments are meaningful for business decisions.

DBSCAN may identify noise observations with label `-1`. Its Silhouette Score is calculated only when a valid set of at least two clusters remains after excluding noise.

## Outputs

Generated files are stored in `outputs/` and `data/processed/`.

The application exports processed customer data, selected features, scaled features, K-Means evaluation results, cluster assignments, cluster profiles, gender distributions, and visualizations.

## Limitations

The dataset contains only 200 customer records and a small number of attributes. Its segments may not represent the wider mall customer population.

The spending score is a mall-assigned indicator, not a complete record of customer purchases. Annual income and spending score alone cannot establish customer profitability or lifetime value.

Clustering results depend on feature selection, scaling, algorithm parameters, and the number of clusters. Different algorithms may produce different segment structures.

The dataset does not include transaction history, product preferences, purchase frequency, or customer retention information. Business recommendations should therefore be treated as exploratory rather than definitive.
