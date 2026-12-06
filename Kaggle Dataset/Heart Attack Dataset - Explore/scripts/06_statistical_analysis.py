from pathlib import Path
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")

group_0 = df.loc[df["output"] == 0, "age"].dropna()
group_1 = df.loc[df["output"] == 1, "age"].dropna()
print("Age summary by target:\n", df.groupby("output")["age"].describe())
print("\nWelch's t-test:", stats.ttest_ind(group_0, group_1, equal_var=False))
print("Mann-Whitney U:", stats.mannwhitneyu(group_0, group_1, alternative="two-sided"))

# Logistic regression provides an inferential baseline; coefficients are associations, not causal effects.
X = sm.add_constant(df.drop(columns="output").astype(float))
y = df["output"]
result = sm.Logit(y, X).fit(disp=False)
print("\nLogistic regression summary:\n", result.summary())
