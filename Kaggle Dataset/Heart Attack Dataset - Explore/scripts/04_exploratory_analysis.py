from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")

print(df.describe().T)
print("\nTarget proportions:\n", df["output"].value_counts(normalize=True))

# Optional visualizations: comment out this section if charts are not needed.
sns.set_theme(style="whitegrid")
for column in df.columns:
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x=column, hue="output" if column != "output" else None, kde=df[column].nunique() > 10)
    plt.title(f"Distribution of {column}")
    plt.tight_layout()
    plt.savefig(OUT / f"distribution_{column}.png", dpi=150)
    plt.close()
