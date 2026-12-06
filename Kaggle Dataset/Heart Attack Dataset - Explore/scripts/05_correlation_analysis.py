from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")

correlation = df.corr(numeric_only=True, method="spearman")
print(correlation["output"].sort_values(ascending=False))

# Optional visualization.
plt.figure(figsize=(11, 8))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Spearman Correlation Matrix")
plt.tight_layout()
plt.savefig(OUT / "correlation_matrix.png", dpi=150)
plt.show()
