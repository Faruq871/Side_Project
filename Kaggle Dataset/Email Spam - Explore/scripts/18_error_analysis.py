import json
import pandas as pd
from _common import split_data, load_model, get_scores, PROCESSED, load_data

_, _, X_test, _, _, y_test = split_data()
df = load_data()
model = load_model()
scores = get_scores(model, X_test)
threshold_path = PROCESSED / "optimal_threshold.json"
threshold = json.loads(threshold_path.read_text())["threshold"] if threshold_path.exists() else 0.5
pred = (scores >= threshold).astype(int)
result = pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred, "score": scores})
if "Email No." in df.columns: result.insert(0, "email_id", df.loc[X_test.index, "Email No."].to_numpy())
result["error_type"] = "Correct"
result.loc[(result.actual == 0) & (result.predicted == 1), "error_type"] = "False Positive"
result.loc[(result.actual == 1) & (result.predicted == 0), "error_type"] = "False Negative"
result.to_csv(PROCESSED / "error_analysis.csv", index=False)
print(result["error_type"].value_counts())
print("\nFalse positives:\n", result[result.error_type == "False Positive"].head(10))
print("\nFalse negatives:\n", result[result.error_type == "False Negative"].head(10))
