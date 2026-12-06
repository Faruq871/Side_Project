import matplotlib.pyplot as plt
import seaborn as sns
from _common import load_data, PROCESSED, TARGET, ID_COL

df = load_data()
X = df.drop(columns=[c for c in [TARGET, ID_COL] if c in df.columns])
df[TARGET].value_counts().sort_index().plot(kind="bar", rot=0)
plt.title("Email Class Distribution")
plt.xlabel("Class (0 = Not Spam, 1 = Spam)")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.savefig(PROCESSED / "class_distribution.png", dpi=150)
plt.close()

df["total_word_frequency"] = X.sum(axis=1)
sns.histplot(data=df, x="total_word_frequency", hue=TARGET, bins=50, element="step", stat="density", common_norm=False)
plt.title("Total Word Frequency by Email Class")
plt.tight_layout()
plt.savefig(PROCESSED / "total_word_frequency.png", dpi=150)
plt.close()
print(df.groupby(TARGET)["total_word_frequency"].describe())
