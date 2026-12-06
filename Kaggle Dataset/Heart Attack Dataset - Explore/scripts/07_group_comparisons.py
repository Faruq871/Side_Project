from pathlib import Path
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")

categorical = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
for column in categorical:
    table = pd.crosstab(df[column], df["output"])
    statistic, p_value, dof, expected = chi2_contingency(table)
    print(f"\n{column}: chi2={statistic:.3f}, p={p_value:.5f}, dof={dof}")
    print(table)

for column in ["age", "trtbps", "chol", "thalachh", "oldpeak"]:
    a = df.loc[df["output"] == 0, column].dropna()
    b = df.loc[df["output"] == 1, column].dropna()
    print(f"\n{column}: Mann-Whitney U={mannwhitneyu(a, b).statistic:.3f}, p={mannwhitneyu(a, b).pvalue:.5f}")
