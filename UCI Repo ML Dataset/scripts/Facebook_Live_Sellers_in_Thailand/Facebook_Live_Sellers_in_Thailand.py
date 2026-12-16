import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

DATASET_NAME = 'Facebook Live Sellers in Thailand'
PLOT_FILE = 'eda_Facebook_Live_Sellers_in_Thailand.png'

dataset = fetch_ucirepo(id=488)
X_raw = dataset.data.features.copy()
y_raw = dataset.data.targets.copy() if dataset.data.targets is not None else pd.DataFrame()
df = pd.concat([X_raw, y_raw], axis=1)
df.columns = [str(c).strip() for c in df.columns]
df = df.loc[:, ~df.columns.duplicated()]
df = df.replace(["?", "*", "NA", "N/A", "nan", "NaN", ""], np.nan)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if not df[c].isnull().all()]
print(f"Dataset: {DATASET_NAME} | Shape: {df.shape} | Numeric Features: {len(num_cols)}")
print(df[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]])
print("\nSkewness:")
print(df[num_cols].skew().round(3))

X_num = SimpleImputer(strategy="median").fit_transform(df[num_cols])
X_scaled = StandardScaler().fit_transform(X_num)

k_range = range(2, 9)
inertias = []
sil_scores = []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

best_k = list(k_range)[int(np.argmax(sil_scores))]
print("\nSilhouette Score Sweep:")
print(pd.DataFrame({"k": list(k_range), "Inertia": inertias, "Silhouette": sil_scores}).round(4))
print(f"Optimal k by Silhouette: {best_k}")

km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42)
df["KMeans_Cluster"] = km_best.fit_predict(X_scaled)
agg = AgglomerativeClustering(n_clusters=best_k)
df["Agglomerative_Cluster"] = agg.fit_predict(X_scaled)
print(f"Agglomerative Silhouette (k={best_k}): {silhouette_score(X_scaled, df['Agglomerative_Cluster']):.4f}")

print("\nCluster Mean Profile (K-Means):")
print(df.groupby("KMeans_Cluster")[num_cols].mean().round(3))

pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(k_range), sil_scores, marker="o", color="#4C72B0")
axes[0].set_title("Silhouette Score by k")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Silhouette Score")

scatter = axes[1].scatter(coords[:, 0], coords[:, 1], c=df["KMeans_Cluster"], cmap="tab10", alpha=0.7)
axes[1].set_title(f"PCA 2D Projection (K-Means k={best_k})")
axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.colorbar(scatter, ax=axes[1], label="Cluster")
plt.tight_layout()
plt.savefig(PLOT_FILE, dpi=150)
plt.close()
