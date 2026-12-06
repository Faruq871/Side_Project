import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from _common import load_xy, PROCESSED

X, y = load_xy()
svd = TruncatedSVD(n_components=2, random_state=1)
components = svd.fit_transform(X)
print("Explained variance ratio:", svd.explained_variance_ratio_)
plt.figure(figsize=(10, 7))
plt.scatter(components[:, 0], components[:, 1], c=y, cmap="coolwarm", alpha=0.5, s=12)
plt.xlabel("SVD Component 1")
plt.ylabel("SVD Component 2")
plt.title("Email Feature Representation using Truncated SVD")
plt.colorbar(label="Class (0 = Not Spam, 1 = Spam)")
plt.tight_layout()
plt.savefig(PROCESSED / "svd_visualization.png", dpi=150)
plt.close()
