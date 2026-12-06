from pathlib import Path
import kagglehub
from kagglehub import KaggleDatasetAdapter

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "olistbr/brazilian-ecommerce"
DATA_FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]

for file_path in DATA_FILES:
    print(f"Loading {file_path}...")
    df = kagglehub.load_dataset(KaggleDatasetAdapter.PANDAS, DATASET, file_path)
    output_path = RAW_DIR / file_path
    df.to_csv(output_path, index=False)
    print(f"Saved {df.shape[0]:,} rows to {output_path}")

print("Dataset loading completed.")
