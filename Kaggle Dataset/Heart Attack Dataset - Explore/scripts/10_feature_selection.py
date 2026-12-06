from pathlib import Path
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X, y = df.drop(columns="output"), df["output"]

mi = mutual_info_classif(X, y, random_state=42)
scores = pd.Series(mi, index=X.columns).sort_values(ascending=False)
print("Mutual information ranking:\n", scores)

selector = SelectKBest(score_func=f_classif, k=8)
selector.fit(X, y)
print("\nANOVA F-score ranking:\n", pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False))
