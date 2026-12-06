from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
X, y = df.drop(columns="output"), df["output"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = DummyClassifier(strategy="prior").fit(X_train, y_train)
pred = model.predict(X_test)
print("Dummy accuracy:", accuracy_score(y_test, pred))
print("Dummy balanced accuracy:", balanced_accuracy_score(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
