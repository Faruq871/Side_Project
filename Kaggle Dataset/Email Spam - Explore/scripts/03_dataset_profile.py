from _common import load_data, PROCESSED, TARGET, ID_COL

df = load_data()
X = df.drop(columns=[c for c in [TARGET, ID_COL] if c in df.columns])
df.describe().T.to_csv(PROCESSED / "descriptive_statistics.csv")
df[TARGET].value_counts().rename_axis("class").to_csv(PROCESSED / "class_distribution.csv")
profile = X.agg(["mean", "std", "min", "max", "nunique"]).T
profile["zero_percentage"] = (X == 0).mean() * 100
profile["missing_percentage"] = X.isna().mean() * 100
profile.to_csv(PROCESSED / "feature_profile.csv")
print("Rows:", len(df), "| Features:", X.shape[1], "\n\nClass distribution:\n", df[TARGET].value_counts(normalize=True))
print("\nFeature profile:\n", profile.describe())
