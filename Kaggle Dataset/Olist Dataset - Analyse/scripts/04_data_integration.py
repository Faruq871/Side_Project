from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

orders = pd.read_csv(DATA_DIR / "olist_orders_features.csv", parse_dates=["order_purchase_timestamp"])
customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
items = pd.read_csv(DATA_DIR / "order_item_features.csv")
payments = pd.read_csv(DATA_DIR / "order_payment_features.csv")
reviews = pd.read_csv(DATA_DIR / "order_review_features.csv")

master = (
    orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
    .merge(items, on="order_id", how="left", validate="one_to_one")
    .merge(payments, on="order_id", how="left", validate="one_to_one")
    .merge(reviews, on="order_id", how="left", validate="one_to_one")
)

assert master["order_id"].is_unique, "The master dataset must contain one row per order."

master.to_csv(DATA_DIR / "olist_master_dataset.csv", index=False)
print(f"Master dataset saved: {master.shape}")
print(master.head())
