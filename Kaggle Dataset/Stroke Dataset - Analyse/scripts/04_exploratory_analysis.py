import matplotlib.pyplot as plt
import seaborn as sns
from _common import load_data, PROCESSED, TARGET, NUMERIC

df = load_data()
df[TARGET].value_counts().sort_index().plot(kind="bar", rot=0)
plt.xticks([0, 1], ["No Stroke", "Stroke"])
plt.title("Stroke Class Distribution")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(PROCESSED / "target_distribution.png", dpi=150)
plt.close()

for col in NUMERIC:
    sns.histplot(data=df, x=col, hue=TARGET, bins=35, element="step", stat="density", common_norm=False)
    plt.title(f"{col} Distribution by Stroke Status")
    plt.tight_layout()
    plt.savefig(PROCESSED / f"{col}_distribution.png", dpi=150)
    plt.close()

sns.boxplot(data=df, x=TARGET, y="age")
plt.title("Age by Stroke Status")
plt.tight_layout()
plt.savefig(PROCESSED / "age_by_stroke.png", dpi=150)
plt.close()