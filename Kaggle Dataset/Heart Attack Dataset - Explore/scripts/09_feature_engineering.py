from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")

# Keep the original encoded columns; add readable categorical versions for analysis.
category_maps = {
    "sex": {0: "female", 1: "male"},
    "cp": {0: "typical_angina", 1: "atypical_angina", 2: "non_anginal_pain", 3: "asymptomatic"},
    "fbs": {0: "false", 1: "true"},
    "exng": {0: "no", 1: "yes"},
    "restecg": {0: "normal", 1: "st_t_abnormality", 2: "lv_hypertrophy"},
    "slp": {0: "upsloping", 1: "flat", 2: "downsloping"}
}
for column, mapping in category_maps.items():
    df[f"{column}_label"] = df[column].map(mapping)

df.to_csv(ROOT / "data" / "processed" / "heart_features.csv", index=False)
print("Saved engineered features:", df.shape)
