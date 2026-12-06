from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X, y = df.drop(columns="output"), df["output"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=500, random_state=42).fit(X_train, y_train)
importance = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=42, scoring="roc_auc")
ranking = pd.Series(importance.importances_mean, index=X.columns).sort_values()
print(ranking.sort_values(ascending=False))
ranking.plot(kind="barh", figsize=(8, 6), title="Permutation Feature Importance")
plt.tight_layout()
plt.show()
