from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")

payment_summary = payments.groupby("payment_type").agg(
    payment_count=("order_id", "count"),
    total_payment=("payment_value", "sum"),
    average_payment=("payment_value", "mean")
).sort_values("total_payment", ascending=False)

print(payment_summary)

# Optional visualization.
payment_summary["total_payment"].plot(kind="bar", figsize=(8, 4))
plt.title("Payment Value by Payment Type")
plt.xlabel("Payment Type")
plt.ylabel("Payment Value (BRL)")
plt.tight_layout()
plt.show()
