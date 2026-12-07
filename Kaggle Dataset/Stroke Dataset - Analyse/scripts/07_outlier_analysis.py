import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from _common import load_data, PROCESSED, NUMERIC

df = load_data()
results = []

for col in NUMERIC:
    values = df[col].dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    results.append({"feature": col, "lower_bound": lower, "upper_bound": upper, "outlier_count": ((values < lower) | (values > upper)).sum(), "outlier_percentage": ((values < lower) | (values > upper)).mean() * 100})
    sns.boxplot(data=df, x=col)
    plt.title(f"Outlier Inspection: {col}")
    plt.tight_layout()
    plt.savefig(PROCESSED / f"{col}_boxplot.png", dpi=150)
    plt.close()

result = pd.DataFrame(results)
result.to_csv(PROCESSED / "outlier_summary.csv", index=False)
print(result.to_string(index=False))