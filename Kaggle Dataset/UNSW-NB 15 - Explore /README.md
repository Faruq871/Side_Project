# UNSW-NB15 Network Intrusion Detection Explorer

An interactive Python application for exploring the UNSW-NB15 network intrusion detection dataset. It provides dataset profiling, exploratory data analysis, statistical testing, binary intrusion detection, multiclass attack classification, model comparison, feature importance, clustering, and dataset export.

## Dataset

Source: [UNSW-NB15 - Kaggle](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15)

Official dataset page: [UNSW Canberra - UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

UNSW-NB15 contains normal network traffic and nine attack categories:

- Analysis
- Backdoors
- DoS
- Exploits
- Fuzzers
- Generic
- Reconnaissance
- Shellcode
- Worms

The application supports two prediction targets:

- `label`: Binary classification, where 0 represents normal traffic and 1 represents attack traffic.
- `attack_cat`: Multiclass classification, representing normal traffic and the attack categories.

The loader expects labelled CSV files with a header row and a `label` column. It recognizes separate training and testing files when their filenames contain `training` or `train`, and `testing` or `test`, respectively.

## Project Structure

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
git clone https://github.com/Faruq871/Side_Project/Kaggle%20Dataset
cd https://github.com/Faruq871/Side_Project/Kaggle%20Dataset
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python main.py
```

The dataset is downloaded through KaggleHub when no local labelled CSV files are available. Local CSV files can also be placed in `data/raw/`.

## Available Functions

| Function | Description |
| --- | --- |
| Dataset Profiling | Inspect dimensions, data types, missing values, duplicates, and target distributions. |
| Preprocessing | Configure missing-value handling, duplicate removal, outlier capping, encoding, and scaling. |
| Exploratory Data Analysis | Examine traffic distributions, attack categories, numerical features, and correlations. |
| Statistical Analysis | Compare normal and attack traffic using Mann-Whitney U and Chi-Square tests. |
| Binary Intrusion Detection | Classify network traffic as normal or malicious. |
| Multiclass Attack Classification | Classify traffic into normal and attack categories. |
| Feature Importance | Evaluate feature importance using permutation importance. |
| Network Traffic Clustering | Explore groups of network traffic records using K-Means. |
| Dataset Export | Export prepared data as CSV or compressed CSV. |

## Classification Models

The application compares:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees

Binary classification reports accuracy, balanced accuracy, attack precision, attack recall, specificity, F1-score, ROC-AUC, and PR-AUC.

Multiclass classification reports accuracy, balanced accuracy, macro precision, macro recall, and macro F1-score.

## Output

Generated figures, statistical test results, model comparisons, confusion matrices, feature importance results, clustering assignments, and trained models are saved in `outputs/`.

Prepared datasets are saved in `data/processed/`.

Downloaded datasets are stored in `data/raw/`.

## Methodological Notes

- `id`, `srcip`, and `dstip` are excluded from predictive features.
- Binary classification uses `label` and excludes `attack_cat` from its features.
- Multiclass classification uses `attack_cat` and excludes `label` from its features.
- Preprocessing transformations are fitted on training data only during classification.
- The application uses the provided train/test files when detected, or a stratified random split when only one labelled dataset is available.
- Partition files are not automatically swapped based on row counts.
- Duplicate handling is configurable. Keeping duplicates is the default.
- Outlier capping is optional and is fitted within the training pipeline.
- Clustering uses a numerical feature sample and is intended for exploratory analysis.
- Permutation importance measures the effect of shuffling a feature on model performance. It does not establish causality.
- Benchmark performance does not guarantee performance on live network traffic.

## Reference

Moustafa, N., and Slay, J. (2015). UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems. Military Communications and Information Systems Conference (MilCIS).

## License

Refer to the original dataset page for licensing and usage conditions. The official UNSW page states that academic research use is permitted and commercial use requires agreement from the dataset authors.
