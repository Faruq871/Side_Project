import matplotlib.pyplot as plt
import seaborn as sns
from _common import load_data, PROCESSED, TARGET, CATEGORICAL

df = load_data()
for col in CATEGORICAL:
    table = pd.crosstab(df[col], df[TARGET], normalize="index") * 100
    table.to_csv(PROCESSED / f"{col}_stroke_rates.csv")
    table.plot(kind="bar", stacked=True, figsize=(9, 5))
    plt.title(f"Stroke Distribution by {col}")
    plt.ylabel("Percentage")
    plt.legend(["No Stroke", "Stroke"], title="Outcome")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PROCESSED / f"{col}_stroke_distribution.png", dpi=150)
    plt.close()
    print(f"\n{col}:\n", pd.crosstab(df[col], df[TARGET]))