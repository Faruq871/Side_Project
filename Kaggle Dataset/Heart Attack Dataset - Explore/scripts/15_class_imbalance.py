from pathlib import Path
import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X, y = df.drop(columns="output"), df["output"]
cv = StratifiedKFold(5, shuffle=True, random_state=42)

pipelines = {
    "Baseline": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000))]),
    "SMOTE": Pipeline([("scale", StandardScaler()), ("smote", SMOTE(random_state=42)), ("model", LogisticRegression(max_iter=2000))])
}
for name, pipeline in pipelines.items():
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=["balanced_accuracy", "f1", "roc_auc"])
    print(name, {metric: scores[f"test_{metric}"].mean() for metric in ["balanced_accuracy", "f1", "roc_auc"]})
