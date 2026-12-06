from _common import load_data, PROCESSED, TARGET, ID_COL
import pandas as pd

df = load_data()
df.columns = df.columns.str.strip()
df = df.drop_duplicates()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)
feature_cols = [c for c in df.columns if c not in [TARGET, ID_COL]]
df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
df = df[df[TARGET].isin([0, 1])].reset_index(drop=True)
df.to_csv(PROCESSED / "emails_clean.csv", index=False)
print(f"Cleaned shape: {df.shape}\nMissing values: {df.isna().sum().sum()}\n\n{df.head()}")
