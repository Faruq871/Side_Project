import pandas as pd
from _common import load_data, PROCESSED, TARGET

df = load_data()
df.columns = df.columns.str.strip()
df = df.drop_duplicates().copy()
for col in ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", TARGET]: df[col] = pd.to_numeric(df[col], errors="coerce")
for col in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]: df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
df = df.dropna(subset=[TARGET])
df = df[df[TARGET].isin([0, 1])].copy()
df[TARGET] = df[TARGET].astype(int)
df = df.reset_index(drop=True)
df.to_csv(PROCESSED / "stroke_clean.csv", index=False)
print(f"Cleaned shape: {df.shape}\nMissing values:\n{df.isna().sum()}\n\nTarget distribution:\n{df[TARGET].value_counts()}")