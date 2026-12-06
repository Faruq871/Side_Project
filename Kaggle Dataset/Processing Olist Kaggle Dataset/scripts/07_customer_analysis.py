from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
df = pd.read_csv(DATA_DIR / "olist_master_dataset.csv", parse_dates=["order_purchase_timestamp"])

customer_summary = df.groupby("customer_unique_id").agg(
    order_count=("order_id", "nunique"),
    total_spent=("total_revenue", "sum"),
    last_purchase=("order_purchase_timestamp", "max")
).sort_values("total_spent", ascending=False)

print(customer_summary.describe())
print("\nTop customers by item revenue:")
print(customer_summary.head(10))

# Optional visualization.
customer_summary["order_count"].value_counts().sort_index().head(15).plot(kind="bar", figsize=(9, 4))
plt.title("Customer Purchase Frequency")
plt.xlabel("Number of Orders")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()
