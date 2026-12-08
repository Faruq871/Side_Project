
# Groceries Market Basket Analysis

An interactive Python application for exploring grocery purchase transactions and discovering product associations. It provides dataset profiling, exploratory data analysis, product frequency analysis, frequent itemset mining, association rule mining, algorithm comparison, customer purchasing analysis, and data export.

## Dataset

Source: [Groceries Dataset - Kaggle](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset)

The dataset contains individual grocery purchase records with three columns:

- `Member_number`: Customer identifier.
- `Date`: Purchase date.
- `itemDescription`: Product description.

Each row represents an item purchased by a customer, rather than a complete transaction.

The application reconstructs transactions using the combination of `Member_number` and `Date`. This assumes that purchases made by the same customer on the same date belong to one basket.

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
git clone  https://github.com/Faruq871/Side_Project/Kaggle%20Dataset
cd  https://github.com/Faruq871/Side_Project/Kaggle%20Dataset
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

The dataset is downloaded through KaggleHub when no local CSV file is available. A local CSV file can also be placed in `data/raw/`.

## Available Functions

| Function | Description |
| --- | --- |
| Dataset Profiling | Inspect purchase records, customers, products, transactions, and basket sizes. |
| Configure Analysis | Set the mining algorithm, minimum support, minimum confidence, minimum lift, and maximum itemset length. |
| Exploratory Data Analysis | Explore product distributions, basket sizes, monthly transactions, and weekday patterns. |
| Product Frequency Analysis | Rank products by the number of transactions containing them. |
| Frequent Itemset Mining | Discover frequently co-occurring product combinations using Apriori or FP-Growth. |
| Association Rule Mining | Generate directional product association rules and evaluate their metrics. |
| Algorithm Comparison | Compare Apriori and FP-Growth execution times and frequent itemset counts. |
| Customer Purchasing Analysis | Summarize transaction frequency and average basket size by customer. |
| Data Export | Export cleaned purchase records, transaction matrices, frequent itemsets, and association rules. |

## Association Rule Metrics

The application uses the following measures:

- Support: The proportion of transactions containing an itemset.
- Confidence: The proportion of transactions containing the antecedent that also contain the consequent.
- Lift: The ratio between observed co-occurrence and the co-occurrence expected under independence.
- Leverage: The difference between observed joint support and expected joint support under independence.
- Conviction: A measure of the implication strength of a rule.

A lift greater than 1 indicates a positive association relative to independent occurrence. It does not establish causation.

## Algorithms

- Apriori: Finds frequent itemsets by iteratively generating and evaluating candidate item combinations.
- FP-Growth: Finds frequent itemsets using an FP-tree structure without explicit candidate generation.

Both algorithms operate on the same transaction matrix and configured support threshold.

## Output

Generated charts and analysis results are stored in `outputs/`.

Exported datasets are stored in `data/processed/`.

Downloaded source data is stored in `data/raw/`.

## Methodological Notes

- A transaction is defined by `Member_number` and `Date`.
- Repeated occurrences of the same product within one customer-date basket are treated as a single item.
- Transaction data is represented as a binary item-presence matrix.
- Minimum support, confidence, lift, and maximum itemset length affect the number of patterns and rules discovered.
- Association rules indicate co-occurrence patterns, not causal relationships.
- Customer identifiers are used to reconstruct transactions and summarize purchase frequency. They are not used as product features.
- The dataset does not include product prices, quantities, profit margins, or inventory information.

