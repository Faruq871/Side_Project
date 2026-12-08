
# Retail Market Basket Analysis

An interactive Python application for analyzing retail transactions and discovering product associations. It provides dataset profiling, exploratory data analysis, product performance analysis, frequent itemset mining, association rule mining, algorithm comparison, customer purchasing analysis, and data export.

## Dataset

Source: [Market Basket Analysis - Kaggle](https://www.kaggle.com/datasets/aslanahmedov/market-basket-analysis)

The dataset contains retail transaction records with the following columns:

- `BillNo`: Invoice or transaction identifier.
- `Itemname`: Purchased product description.
- `Quantity`: Number of units purchased.
- `Date`: Transaction date.
- `Price`: Unit price.
- `CustomerID`: Customer identifier.
- `Country`: Customer country.

The original file is commonly distributed as `Assignment-1_Data.csv`. The application supports semicolon-delimited files, UTF-8 BOM encoding, and comma-decimal numeric values.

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

The dataset is downloaded through KaggleHub when a local CSV file is not selected. A local CSV file can also be placed in `data/raw/`.

## Available Functions

| Function | Description |
| --- | --- |
| Dataset Profiling | Inspect data dimensions, missing values, cancellations, transactions, customers, and products. |
| Configure Data Cleaning | Choose whether to exclude cancelled invoices, nonpositive rows, and exact duplicate rows. |
| Configure Market Basket Analysis | Set the mining algorithm, minimum support, minimum confidence, minimum lift, and maximum itemset length. |
| Exploratory Data Analysis | Explore product revenue, monthly sales, and country performance. |
| Product Performance Analysis | Rank products by units sold, revenue, or transaction count. |
| Frequent Itemset Mining | Find frequently purchased product combinations using Apriori or FP-Growth. |
| Association Rule Mining | Generate product association rules and evaluate their support, confidence, lift, leverage, and conviction. |
| Algorithm Comparison | Compare Apriori and FP-Growth execution times and frequent itemset counts. |
| Customer Purchasing Analysis | Summarize customer frequency, recency, monetary value, and average order value. |
| Export Data | Export cleaned sales records and summarized sales or customer data. |

## Analysis Methods

### Frequent Itemset Mining

Apriori and FP-Growth identify product combinations that appear frequently across transactions.

### Association Rules

The application calculates:

- Support: Proportion of transactions containing the antecedent and consequent.
- Confidence: Conditional frequency of the consequent given the antecedent.
- Lift: Observed co-occurrence relative to independent occurrence.
- Leverage: Difference between observed and expected joint support.
- Conviction: Measure of implication strength for an association rule.

A lift greater than 1 indicates a positive association relative to independence. It does not establish causation.

### Customer Purchasing Analysis

Customer summaries include:

- Recency: Days since the customer's latest recorded purchase.
- Frequency: Number of distinct invoices.
- Monetary: Total recorded sales value.
- Average Order Value: Monetary value divided by invoice count.

## Data Preparation

- `BillNo` identifies individual transactions.
- Invoice numbers beginning with `C` are treated as cancellations.
- Rows with nonpositive quantities or prices are excluded by default for sales analysis.
- Missing customer IDs are retained for transaction analysis but excluded from customer-level analysis.
- Exact duplicate rows are retained by default.
- Repeated products within one invoice count as one item for binary basket analysis, while their quantities remain included in sales summaries.

## Output

Generated charts and analysis results are stored in `outputs/`.

Exported datasets are stored in `data/processed/`.

Downloaded source data is stored in `data/raw/`.

## Limitations

- Transaction-level associations do not establish causal relationships.
- The dataset does not provide reliable stock availability or product cost information.
- Recorded revenue is calculated as `Quantity * Price`; it should not automatically be interpreted as profit.
- Customer purchasing metrics describe the observation period in the dataset, not necessarily customers' current behavior.
- Results depend on the cancellation and return filtering configuration.
