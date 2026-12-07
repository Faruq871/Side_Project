import json
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from _common import split_data, load_data, load_model, get_scores, PROCESSED

_, _, X_test, _, _, y_test = split_data()
df = load_data()
model = load_model()
scores = get_scores(model, X_test)
threshold_file = PROCESSED / "optimal_threshold.json"
threshold = json.loads(threshold_file.read_text())["threshold_f2"] if threshold_file.exists() else 0.5
data = X_test.copy()
data["actual"], data["predicted"] = y_test.to_numpy(), (scores >= threshold).astype(int)
data["age_group"] = pd.cut(data["age"], bins=[0, 18, 40, 60, 100], labels=["0-18", "19-40", "41-60", "61+"], include_lowest=True)

results = []
for feature in ["gender", "age_group"]:
    for group, part in data.groupby(feature, observed=True):
        results.append({"feature": feature, "group": str(group), "samples": len(part), "stroke_cases": int(part.actual.sum()), "stroke_prevalence": part.actual.mean(), "predicted_positive_rate": part.predicted.mean(), "precision": precision_score(part.actual, part.predicted, zero_division=0), "recall": recall_score(part.actual, part.predicted, zero_division=0)})

result = pd.DataFrame(results)
result.to_csv(PROCESSED / "subgroup_performance.csv", index=False)
print(result.to_string(index=False))