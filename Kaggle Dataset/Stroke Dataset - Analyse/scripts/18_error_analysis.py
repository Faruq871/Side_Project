import json
import pandas as pd
from _common import split_data, load_data, load_model, get_scores, PROCESSED

_, _, X_test, _, _, y_test = split_data()
df = load_data()
model = load_model()
scores = get_scores(model, X_test)
threshold_file = PROCESSED / "optimal_threshold.json"
threshold = json.loads(threshold_file.read_text())["threshold_f2"] if threshold_file.exists() else 0.5
result = pd.DataFrame({"actual": y_test.to_numpy(), "predicted": (scores >= threshold).astype(int), "score": scores})
if "id" in df.columns: result.insert(0, "id", df.loc[X_test.index, "id"].to_numpy())
result["error_type"] = "Correct"
result.loc[(result.actual == 0) & (result.predicted == 1), "error_type"] = "False Positive"
result.loc[(result.actual == 1) & (result.predicted == 0), "error_type"] = "False Negative"
result.to_csv(PROCESSED / "error_analysis.csv", index=False)
print(result["error_type"].value_counts())
print("\nFalse negatives:\n", result[result.error_type == "False Negative"].head(20))
print("\nFalse positives:\n", result[result.error_type == "False Positive"].head(20))