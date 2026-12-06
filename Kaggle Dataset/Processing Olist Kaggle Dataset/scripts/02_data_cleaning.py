from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

tables = {path.stem: pd.read_csv(path) for path in RAW_DIR.glob("*.csv")}

datetime_columns = {
    "olist_orders_dataset": [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ],
    "olist_order_reviews_dataset": ["review_creation_date", "review_answer_timestamp"],
    "olist_order_items_dataset": ["shipping_limit_date"],
}

for table_name, columns in datetime_columns.items():
    df = tables[table_name]
    for column in columns:
        df[column] = pd.to_datetime(df[column], errors="coerce")

tables["olist_orders_dataset"] = tables["olist_orders_dataset"].drop_duplicates(subset="order_id")
tables["olist_customers_dataset"] = tables["olist_customers_dataset"].drop_duplicates(subset="customer_id")
tables["olist_products_dataset"] = tables["olist_products_dataset"].drop_duplicates(subset="product_id")
tables["olist_sellers_dataset"] = tables["olist_sellers_dataset"].drop_duplicates(subset="seller_id")

for table_name, df in tables.items():
    output_path = PROCESSED_DIR / f"{table_name}.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {table_name}: {df.shape}")

print("Basic cleaning completed. Missing values were retained for further inspection.")
