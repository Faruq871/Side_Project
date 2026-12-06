from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "heart_clean.csv")

descriptions = {
    "age": "Age in years",
    "sex": "Sex (encoded as 0 or 1 in the source dataset)",
    "cp": "Chest pain type (encoded category)",
    "trtbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar indicator (> 120 mg/dl)",
    "restecg": "Resting electrocardiographic result (encoded category)",
    "thalachh": "Maximum heart rate achieved",
    "exng": "Exercise-induced angina indicator",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slp": "Slope of the peak exercise ST segment (encoded category)",
    "caa": "Number of major vessels visualized by fluoroscopy (encoded count)",
    "thall": "Thalassemia test result (encoded category)",
    "output": "Source target label (0 or 1); verify the dataset's definition before interpretation"
}
dictionary = pd.DataFrame({"column": df.columns, "description": [descriptions.get(c, "No description available") for c in df.columns], "dtype": [str(df[c].dtype) for c in df.columns], "missing": [df[c].isna().sum() for c in df.columns], "unique_values": [df[c].nunique() for c in df.columns]})
print(dictionary.to_string(index=False))
dictionary.to_csv(ROOT / "data" / "processed" / "data_dictionary.csv", index=False)
