from _common import load_data

df = load_data()
print(df.head(), "\n\nShape:", df.shape, "\n\nColumns:", df.columns.tolist())
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicates:", df.duplicated().sum())
print("\nTarget distribution:\n", df["stroke"].value_counts(dropna=False))
print("\nTarget proportion:\n", df["stroke"].value_counts(normalize=True))
print("\nUnique values:\n", df.nunique())
df.info()