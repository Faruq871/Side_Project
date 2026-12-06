from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")
numeric = ["age", "trtbps", "chol", "thalachh", "oldpeak"]

for column in numeric:
    q1, q3 = df[column].quantile([0.25, 0.75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    count = ((df[column] < lower) | (df[column] > upper)).sum()
    print(f"{column}: {count} IQR outliers; bounds=({lower:.2f}, {upper:.2f})")

print("\nOutlier flags are for investigation, not automatic deletion. Clinical values can be valid extremes.")
