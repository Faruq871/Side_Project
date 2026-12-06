from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X, y = df.drop(columns="output"), df["output"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipeline = Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True))])
parameters = {"model__C": [0.01, 0.1, 1, 10, 100], "model__kernel": ["linear", "rbf"], "model__gamma": ["scale", "auto"]}
search = RandomizedSearchCV(pipeline, parameters, n_iter=10, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=42), random_state=42, n_jobs=-1)
search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)
print("Best CV ROC-AUC:", search.best_score_)
print("Held-out ROC-AUC:", search.score(X_test, y_test))
