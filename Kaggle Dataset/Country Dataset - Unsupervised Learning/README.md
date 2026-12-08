
# Unsupervised Learning on Country Data

A Python project for grouping countries based on socio-economic and health indicators using unsupervised learning.

## Dataset

Source: [Unsupervised Learning on Country Data](https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data)

Dataset ID: `rohan0301/unsupervised-learning-on-country-data`

The dataset contains information about 167 countries and nine numerical indicators.

| Feature | Description |
|---|---|
| `country` | Country name |
| `child_mort` | Under-five mortality rate per 1,000 live births |
| `exports` | Exports as a percentage of GDP per capita |
| `health` | Health expenditure as a percentage of GDP |
| `imports` | Imports as a percentage of GDP per capita |
| `income` | Net income per person |
| `inflation` | Annual GDP growth rate measurement |
| `life_expec` | Life expectancy at birth |
| `total_fer` | Total fertility rate |
| `gdpp` | GDP per capita |

## Features

The program provides dataset inspection, data cleaning, descriptive statistics, correlation analysis, distribution plots, feature selection, scaling, and optional logarithmic transformation.

Available clustering algorithms:

- K-Means with elbow method and silhouette evaluation.
- Agglomerative Clustering with selectable linkage methods.
- DBSCAN with configurable parameters.

PCA is used to visualize clusters in two dimensions. The program also generates cluster profiles and lists the countries assigned to each cluster.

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

Choose an operation from the interactive menu. To perform country segmentation, select the clustering option, choose the features, configure preprocessing, and select an algorithm.

## Output

Generated files are stored in `outputs/`.

| File | Description |
|---|---|
| `country_segments.csv` | Country records with assigned cluster labels |
| `cluster_profiles.csv` | Mean, median, and count statistics for each cluster |
| `cluster_sizes.csv` | Number of countries in each cluster |
| `kmeans_evaluation.csv` | K-Means inertia and silhouette scores |

Visualizations are saved in `outputs/figures/`.

## Limitations

Clustering results depend on feature selection, scaling, transformations, and algorithm parameters. The dataset represents a particular collection of country indicators and should not be treated as a complete or current measure of national development.

Cluster labels are mathematical groupings, not official development classifications. A cluster with lower income or GDP per capita may warrant further investigation, but clustering alone cannot determine aid eligibility or establish policy priorities.
