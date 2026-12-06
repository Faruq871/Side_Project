from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
translation = pd.read_csv(DATA_DIR / "product_category_name_translation.csv")

product_sales = items.groupby("product_id").agg(
    units_sold=("order_item_id", "count"),
    item_revenue=("price", "sum")
).sort_values("item_revenue", ascending=False)

category_sales = (
    items.merge(products, on="product_id", how="left")
    .merge(translation, on="product_category_name", how="left")
    .groupby("product_category_name_english", dropna=False)
    .agg(units_sold=("order_item_id", "count"), item_revenue=("price", "sum"))
    .sort_values("item_revenue", ascending=False)
)

print("Top products:")
print(product_sales.head(10))
print("\nTop categories:")
print(category_sales.head(10))

# Optional visualization.
category_sales["item_revenue"].head(10).sort_values().plot(kind="barh", figsize=(9, 5))
plt.title("Top 10 Product Categories by Item Revenue")
plt.xlabel("Revenue (BRL)")
plt.tight_layout()
plt.show()
