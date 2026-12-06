from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
df = pd.read_csv(DATA_DIR / "olist_master_dataset.csv")

columns = ["total_revenue", "total_freight", "total_items", "total_payment", "review_score", "delivery_days"]
available_columns = [column for column in columns if column in df.columns]

print(df[available_columns].describe().T)
print("\nOrder status:")
print(df["order_status"].value_counts(dropna=False))
print("\nUnique customers:", df["customer_unique_id"].nunique())
print("Unique orders:", df["order_id"].nunique())
