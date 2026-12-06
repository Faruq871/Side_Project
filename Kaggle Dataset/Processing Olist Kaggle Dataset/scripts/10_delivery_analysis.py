from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
orders = pd.read_csv(DATA_DIR / "olist_orders_features.csv")

delivered = orders.dropna(subset=["delivery_delay_days"]).copy()
delivered["delivery_status"] = delivered["delivery_delay_days"].gt(0).map({True: "Late", False: "On time"})

print("Delivery delay summary:")
print(delivered["delivery_delay_days"].describe())
print("\nDelivery status:")
print(delivered["delivery_status"].value_counts(normalize=True).mul(100).round(2))

# Optional visualization.
sns.histplot(data=delivered, x="delivery_delay_days", bins=40, kde=True)
plt.title("Delivery Difference from Estimated Date")
plt.xlabel("Days (positive = late)")
plt.tight_layout()
plt.show()
