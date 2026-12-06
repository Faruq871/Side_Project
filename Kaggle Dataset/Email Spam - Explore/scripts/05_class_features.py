import matplotlib.pyplot as plt
from _common import load_data, PROCESSED, TARGET, ID_COL

df = load_data()
X = df.drop(columns=[c for c in [TARGET, ID_COL] if c in df.columns])
means = X.assign(target=df[TARGET]).groupby("target").mean().T
presence = X.gt(0).assign(target=df[TARGET]).groupby("target").mean().T
means.to_csv(PROCESSED / "mean_word_frequency_by_class.csv")
presence.to_csv(PROCESSED / "word_presence_by_class.csv")

for label, title in [(0, "Non-Spam"), (1, "Spam")]:
    top = means[label].nlargest(20).sort_values()
    top.plot(kind="barh", figsize=(9, 7), title=f"Top 20 Word Features: {title}")
    plt.xlabel("Mean Word Frequency")
    plt.tight_layout()
    plt.savefig(PROCESSED / f"top_features_{label}.png", dpi=150)
    plt.close()
print("Saved class-conditional feature summaries.")
