from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "heart.csv"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)
df.columns = df.columns.str.strip().str.lower()
df = df.drop_duplicates().reset_index(drop=True)

expected = {"age", "sex", "cp", "trtbps", "chol", "fbs", "restecg", "thalachh", "exng", "oldpeak", "slp", "caa", "thall", "output"}
missing_columns = expected.difference(df.columns)
if missing_columns:
    raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("Missing values after type conversion:\n", df.isna().sum())
df.to_csv(OUT / "heart_clean.csv", index=False)
print(f"Saved cleaned dataset: {df.shape}")
