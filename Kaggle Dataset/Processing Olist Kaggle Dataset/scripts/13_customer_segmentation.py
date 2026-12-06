from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
df = pd.read_csv(DATA_DIR / "olist_master_dataset.csv", parse_dates=["order_purchase_timestamp"])

reference_date = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
rfm = df.dropna(subset=["customer_unique_id", "order_purchase_timestamp"]).groupby("customer_unique_id").agg(
    recency=("order_purchase_timestamp", lambda x: (reference_date - x.max()).days),
    frequency=("order_id", "nunique"),
    monetary=("total_revenue", "sum")
).dropna()

# Log transform reduces the influence of highly skewed monetary and frequency values.
rfm_scaled_input = rfm[["recency", "frequency", "monetary"]].copy()
rfm_scaled_input[["frequency", "monetary"]] = rfm_scaled_input[["frequency", "monetary"]].clip(lower=0)
rfm_scaled_input = rfm_scaled_input.apply(lambda column: column if column.name == "recency" else __import__("numpy").log1p(column))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(rfm_scaled_input)

model = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["cluster"] = model.fit_predict(X_scaled)

print("Silhouette score:", silhouette_score(X_scaled, rfm["cluster"]))
print("\nCluster profile:")
print(rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean().round(2))

# Optional visualization.
sns.scatterplot(data=rfm, x="frequency", y="monetary", hue="cluster", palette="viridis")
plt.title("Customer Segments")
plt.tight_layout()
plt.show()

rfm.to_csv(DATA_DIR / "customer_rfm_segments.csv")
print("Saved customer_rfm_segments.csv")
