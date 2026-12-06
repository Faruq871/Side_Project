import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from _common import load_xy, PROCESSED

X, y = load_xy()
X_svd = TruncatedSVD(n_components=min(50, X.shape[1] - 1), random_state=1).fit_transform(X)
results = []

for k in range(2, 9):
    model = KMeans(n_clusters=k, n_init=10, random_state=1)
    labels = model.fit_predict(X_svd)
    results.append({"clusters": k, "inertia": model.inertia_, "silhouette": silhouette_score(X_svd, labels), "adjusted_rand_index": adjusted_rand_score(y, labels)})

result = pd.DataFrame(results)
result.to_csv(PROCESSED / "clustering_comparison.csv", index=False)
best_k = int(result.loc[result["silhouette"].idxmax(), "clusters"])
labels = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(X_svd)
pd.DataFrame({"cluster": labels, "actual_class": y.to_numpy()}).to_csv(PROCESSED / "cluster_assignments.csv", index=False)
print(result.to_string(index=False))
