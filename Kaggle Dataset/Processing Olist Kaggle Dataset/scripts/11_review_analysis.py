from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")

print("Review score distribution:")
print(reviews["review_score"].value_counts().sort_index())
print("\nAverage review score:", reviews["review_score"].mean())

# Optional visualization.
sns.countplot(data=reviews, x="review_score")
plt.title("Customer Review Score Distribution")
plt.xlabel("Review Score")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.show()
