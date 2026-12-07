import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
from statsmodels.stats.multitest import multipletests
from _common import load_data, PROCESSED, TARGET, NUMERIC, CATEGORICAL

df = load_data()
results = []

for col in NUMERIC:
    a, b = df.loc[df[TARGET] == 0, col].dropna(), df.loc[df[TARGET] == 1, col].dropna()
    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    results.append({"feature": col, "test": "Mann-Whitney U", "statistic": stat, "p_value": p})

for col in CATEGORICAL:
    table = pd.crosstab(df[col], df[TARGET])
    stat, p, _, _ = chi2_contingency(table)
    results.append({"feature": col, "test": "Chi-square", "statistic": stat, "p_value": p})

result = pd.DataFrame(results)
result["adjusted_p_value"] = multipletests(result["p_value"], method="fdr_bh")[1]
result["significant"] = result["adjusted_p_value"] < 0.05
result.sort_values("adjusted_p_value").to_csv(PROCESSED / "statistical_tests.csv", index=False)
print(result.sort_values("adjusted_p_value").to_string(index=False))