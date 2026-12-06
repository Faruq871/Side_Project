from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv", parse_dates=[
    "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date"
])

items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")

orders["delivery_days"] = (orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400
orders["estimated_delivery_days"] = (orders["order_estimated_delivery_date"] - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400
orders["delivery_delay_days"] = (orders["order_delivered_customer_date"] - orders["order_estimated_delivery_date"]).dt.total_seconds() / 86400
orders["purchase_year"] = orders["order_purchase_timestamp"].dt.year
orders["purchase_month"] = orders["order_purchase_timestamp"].dt.month
orders["purchase_day"] = orders["order_purchase_timestamp"].dt.day_name()
orders["purchase_hour"] = orders["order_purchase_timestamp"].dt.hour

item_features = items.groupby("order_id").agg(
    total_items=("order_item_id", "count"),
    total_revenue=("price", "sum"),
    total_freight=("freight_value", "sum"),
    unique_products=("product_id", "nunique"),
    unique_sellers=("seller_id", "nunique")
).reset_index()

payment_features = payments.groupby("order_id").agg(
    total_payment=("payment_value", "sum"),
    payment_count=("payment_sequential", "count"),
    payment_installments=("payment_installments", "max")
).reset_index()

review_features = reviews.groupby("order_id").agg(
    review_score=("review_score", "mean"),
    review_count=("review_id", "nunique")
).reset_index()

for name, df in {
    "olist_orders_features": orders,
    "order_item_features": item_features,
    "order_payment_features": payment_features,
    "order_review_features": review_features
}.items():
    df.to_csv(DATA_DIR / f"{name}.csv", index=False)
    print(f"Saved {name}: {df.shape}")

print("Feature engineering completed.")
