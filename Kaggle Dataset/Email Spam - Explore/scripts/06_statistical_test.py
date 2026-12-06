import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from _common import load_xy, PROCESSED

X, y = load_xy()
results = []
for col in X.columns:
    a, b = X.loc[y == 0, col], X.loc[y == 1, col]
    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    results.append((col, stat, p, a.median(), b.median()))
result = pd.DataFrame(results, columns=["feature", "statistic", "p_value", "non_spam_median", "spam_median"])
result["adjusted_p_value"] = multipletests(result["p_value"], method="fdr_bh")[1]
result["significant"] = result["adjusted_p_value"] < 0.05
result.sort_values("adjusted_p_value").to_csv(PROCESSED / "statistical_tests.csv", index=False)
print(result.sort_values("adjusted_p_value").head(30).to_string(index=False))
