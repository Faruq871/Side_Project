
# Online Retail Customer Analytics

An interactive Python application for analyzing retail sales, product performance, customer behavior, and customer segments. It provides dataset profiling, sales analysis, cancellation analysis, product analysis, country analysis, RFM analysis, K-Means clustering, and data export.

## Dataset

Source: [Online Retail Dataset - Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/online-retail-dataset)

Original source: [UCI Machine Learning Repository - Online Retail II](https://archive.ics.uci.edu/dataset/502/online_retail+ii)

Online Retail II contains 1,067,371 transaction line items from a UK-based online retailer. It covers transactions from December 2009 to December 2011.

The dataset contains eight primary columns:

| Column | Description |
| --- | --- |
| `InvoiceNo` | Invoice identifier. Values beginning with `C` indicate cancellations. |
| `StockCode` | Product identifier. |
| `Description` | Product description. |
| `Quantity` | Number of units in the line item. |
| `InvoiceDate` | Date and time of the invoice. |
| `UnitPrice` | Unit price in GBP. |
| `CustomerID` | Customer identifier. |
| `Country` | Customer country. |

Each row represents an invoice line item, not an entire invoice. The application aggregates line items when calculating invoice-level and customer-level metrics.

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

The dataset is downloaded through KaggleHub when no local dataset is selected. Supported local formats include CSV and Excel workbooks.

Place local dataset files in `data/raw/`.

## Available Functions

| Function | Description |
| --- | --- |
| Dataset Profiling | Inspect dimensions, data types, missing values, duplicates, cancellations, and transaction statistics. |
| Data Cleaning | Configure cancellation filtering, nonpositive quantity filtering, nonpositive price filtering, and duplicate handling. |
| Sales Overview | Analyze revenue, units sold, invoices, customers, and monthly sales trends. |
| Cancellation and Return Analysis | Examine cancellation invoices and negative-quantity records. |
| Product Performance | Rank products by revenue, units sold, and invoice count. |
| Country Performance | Compare sales and customer activity across countries. |
| Customer RFM Analysis | Calculate recency, frequency, and monetary value and assign customer segments. |
| K-Means Segmentation | Cluster customers using standardized RFM features. |
| Data Export | Export cleaned sales records and analytical summaries. |

## Sales Metrics

Revenue is calculated as:

```python
Revenue = Quantity * UnitPrice
```

Average order value is calculated as total revenue divided by the number of unique invoices.

Revenue is expressed in British pounds (GBP), based on the dataset's unit price field.

## Customer Analytics

The RFM analysis uses three measures:

- Recency: Number of days since the customer's latest purchase.
- Frequency: Number of distinct invoices associated with the customer.
- Monetary: Total recorded revenue associated with the customer.

RFM scores are used to assign descriptive segments such as Champions, Loyal Customers, Potential Loyalists, At Risk, and Hibernating.

K-Means uses the numerical RFM features after standardization. The number of clusters is configurable.

## Data Preparation

- Invoice identifiers are kept as strings to preserve cancellation prefixes.
- Invoices beginning with `C` are identified as cancellations.
- Negative quantities are treated as return or adjustment records, not ordinary positive sales.
- Nonpositive quantities and prices are excluded from the sales analysis by default.
- Missing customer identifiers are retained in sales and product analyses but excluded from customer-level RFM analysis.
- Exact duplicate removal is configurable.
- For Excel workbooks containing multiple sheets, exact duplicate records appearing in later sheets are removed across sheets. Duplicates within an individual sheet are left for the configured cleaning step.
- Additional derived values are calculated locally rather than treated as source fields.

## Output

Generated charts and analysis results are saved in `outputs/`.

Exported datasets are saved in `data/processed/`.

Downloaded source files are stored in `data/raw/`.

## Methodological Notes

- A transaction is identified by `InvoiceNo`.
- Product performance is aggregated by `StockCode`.
- Customer metrics use only rows with an available `CustomerID`.
- Cancellation and return analysis is performed on the original dataset rather than only on filtered sales records.
- Revenue is not the same as profit because product costs, shipping costs, taxes, and other expenses are not provided.
- RFM segments are descriptive groupings, not validated predictions of future customer behavior.
- K-Means results depend on the feature scaling and selected number of clusters.

## Reference

Chen, D. (2019). Online Retail II [Dataset]. 