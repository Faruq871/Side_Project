from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = PROCESSED / "models"
TARGET = "Prediction"
ID_COL = "Email No."

for path in [RAW, PROCESSED, MODELS]: path.mkdir(parents=True, exist_ok=True)

def load_data():
    path = PROCESSED / "emails_clean.csv" if (PROCESSED / "emails_clean.csv").exists() else RAW / "emails.csv"
    if not path.exists(): raise FileNotFoundError("Run 00_load_data.py first.")
    return pd.read_csv(path)

def load_xy():
    df = load_data()
    if TARGET not in df.columns: raise ValueError(f"Missing target column: {TARGET}")
    X = df.drop(columns=[c for c in [TARGET, ID_COL] if c in df.columns]).apply(pd.to_numeric, errors="coerce").fillna(0)
    y = pd.to_numeric(df[TARGET], errors="coerce").astype(int)
    if (X < 0).any().any(): raise ValueError("Word-frequency features must be non-negative.")
    return X, y

def split_data():
    X, y = load_xy()
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test

def get_scores(model, X):
    if hasattr(model, "predict_proba"): return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"): return model.decision_function(X)
    return model.predict(X)

def evaluate(y_true, y_pred, scores):
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0), "recall": recall_score(y_true, y_pred, zero_division=0), "f1": f1_score(y_true, y_pred, zero_division=0), "roc_auc": roc_auc_score(y_true, scores), "average_precision": average_precision_score(y_true, scores)}

def save_json(data, path):
    Path(path).write_text(json.dumps(data, indent=4), encoding="utf-8")

def load_model():
    path = MODELS / "best_model.joblib"
    if not path.exists(): raise FileNotFoundError("Run 10_model_comparison.py first.")
    return joblib.load(path)
