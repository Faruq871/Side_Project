from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X = df.drop(columns="output")
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2, random_state=42)
components = pca.fit_transform(X_scaled)
print("PCA explained variance:", pca.explained_variance_ratio_)
print("Total explained variance:", pca.explained_variance_ratio_.sum())

for k in range(2, 7):
    labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(X_scaled)
    print(f"k={k}: silhouette={silhouette_score(X_scaled, labels):.4f}")

# Clusters are exploratory patterns, not clinical diagnoses or validated risk groups.
