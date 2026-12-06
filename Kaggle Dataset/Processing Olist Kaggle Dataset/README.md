# Processing Olist Kaggle Dataset

A sequential Python project for loading, cleaning, exploring, and analyzing the Brazilian E-Commerce Public Dataset by Olist.

The repository is organized as a set of independent Python scripts. Each script represents a stage of the workflow, similar to running cells in a Jupyter Notebook. Run the scripts in numerical order when you need the complete workflow, or skip optional analysis and visualization scripts when they are not relevant to your work.

## Dataset

The project uses the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

The dataset contains related tables covering orders, customers, products, sellers, payments, reviews, and geolocation. The scripts in this repository focus on the main e-commerce tables.

## Requirements

Python 3.9 or later is recommended.

Install the dependencies:

```bash
pip install -r requirements.txt
```

KaggleHub may require authentication depending on your environment and Kaggle access settings. Configure your Kaggle credentials before loading the dataset if prompted.

## Repository Structure

```text
Processing Olist Kaggle Dataset/
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
│   ├── 00_load_data.py
│   ├── 01_data_inspection.py
│   ├── 02_data_cleaning.py
│   ├── 03_feature_engineering.py
│   ├── 04_data_integration.py
│   ├── 05_descriptive_statistics.py
│   ├── 06_sales_analysis.py
│   ├── 07_customer_analysis.py
│   ├── 08_product_analysis.py
│   ├── 09_payment_analysis.py
│   ├── 10_delivery_analysis.py
│   ├── 11_review_analysis.py
│   ├── 12_statistical_analysis.py
│   └── 13_customer_segmentation.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Workflow

Run each script from the repository root:

```bash
python scripts/00_load_data.py
python scripts/01_data_inspection.py
python scripts/02_data_cleaning.py
python scripts/03_feature_engineering.py
python scripts/04_data_integration.py
```

After preparing the master dataset, run the analysis scripts you need:

```bash
python scripts/05_descriptive_statistics.py
python scripts/06_sales_analysis.py
python scripts/07_customer_analysis.py
python scripts/08_product_analysis.py
python scripts/09_payment_analysis.py
python scripts/10_delivery_analysis.py
python scripts/11_review_analysis.py
python scripts/12_statistical_analysis.py
python scripts/13_customer_segmentation.py
```

The analysis scripts are separate so that you can run only the topics you need. Scripts containing charts include an optional visualization section that can be commented out.

## Data Output

- `data/raw/` stores the CSV files loaded from Kaggle.
- `data/processed/` stores cleaned tables, engineered features, and the integrated order-level dataset.

Generated data files are excluded from Git through `.gitignore`. Run the loading and processing scripts locally to recreate them.

## Notes

The master dataset is designed to contain one row per order. Order items, payments, and reviews are aggregated by `order_id` before integration to avoid multiplying rows during joins.

`total_revenue` represents the sum of item prices, excluding freight. It should not be interpreted as profit or net revenue.

The dataset is historical and should not be treated as a representation of current e-commerce activity. Review the dataset's license and terms before redistributing data or derived files.

## License

The dataset is provided by Olist under its stated Kaggle dataset license. This repository's code is provided for educational and analytical use. Check the dataset page for the applicable data license before reuse or redistribution.
