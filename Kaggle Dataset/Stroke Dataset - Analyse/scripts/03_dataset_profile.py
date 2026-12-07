from _common import load_data, PROCESSED, TARGET, ID_COL, NUMERIC

df = load_data()
X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
df.describe(include="all").T.to_csv(PROCESSED / "descriptive_statistics.csv")
df[TARGET].value_counts().rename_axis("class").to_csv(PROCESSED / "class_distribution.csv")
profile = X.describe(include="all").T
profile["missing_percentage"] = X.isna().mean() * 100
profile["unique_values"] = X.nunique()
profile.to_csv(PROCESSED / "feature_profile.csv")
print("Rows:", len(df), "| Features:", X.shape[1])
print("\nTarget prevalence:", round(df[TARGET].mean() * 100, 2), "%")
print("\nNumerical profile:\n", df[NUMERIC].describe())