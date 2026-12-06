import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from _common import load_xy, PROCESSED

X, _ = load_xy()
selected = X.var().nlargest(60).index
corr = X[selected].corr()
pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().rename("correlation").reset_index()
pairs.columns = ["feature_1", "feature_2", "correlation"]
pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).to_csv(PROCESSED / "top_correlations.csv", index=False)

plt.figure(figsize=(16, 13))
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Correlation of the 60 Highest-Variance Features")
plt.tight_layout()
plt.savefig(PROCESSED / "feature_correlation.png", dpi=150)
plt.close()
print(pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).head(20))
