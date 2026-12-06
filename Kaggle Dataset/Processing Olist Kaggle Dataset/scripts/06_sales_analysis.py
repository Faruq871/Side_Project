from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
df = pd.read_csv(DATA_DIR / "olist_master_dataset.csv", parse_dates=["order_purchase_timestamp"])

sales = df.dropna(subset=["order_purchase_timestamp", "total_revenue"]).copy()
monthly_sales = sales.set_index("order_purchase_timestamp").resample("MS")["total_revenue"].sum()

print("Total item revenue (BRL):", sales["total_revenue"].sum())
print("Average order value (BRL):", sales.groupby("order_id")["total_revenue"].sum().mean())
print("\nMonthly sales:")
print(monthly_sales)

# Optional visualization: comment out this section if charts are not needed.
plt.figure(figsize=(12, 5))
sns.lineplot(x=monthly_sales.index, y=monthly_sales.values, marker="o")
plt.title("Monthly Item Revenue")
plt.xlabel("Purchase Month")
plt.ylabel("Revenue (BRL)")
plt.tight_layout()
plt.show()
