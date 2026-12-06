from _common import load_data

df = load_data()
print(df.head(), "\n\nShape:", df.shape, "\n\nColumns:", df.columns.tolist())
print("\nData types:\n", df.dtypes.value_counts())
print("\nMissing values:\n", df.isnull().sum().sort_values(ascending=False).head(20))
print("\nDuplicates:", df.duplicated().sum())
print("\nTarget distribution:\n", df["Prediction"].value_counts(dropna=False))
print("\nMemory usage:", round(df.memory_usage(deep=True).sum() / 1024**2, 2), "MB")
df.info()
