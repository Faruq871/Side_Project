import pandas as pd
from sklearn.inspection import permutation_importance
from _common import split_data, load_model, PROCESSED

_, X_val, _, _, y_val, _ = split_data()
model = load_model()
result = permutation_importance(model, X_val, y_val, scoring="average_precision", n_repeats=10, random_state=42, n_jobs=1)
importance = pd.DataFrame({"feature": X_val.columns, "importance_mean": result.importances_mean, "importance_std": result.importances_std})
importance.sort_values("importance_mean", ascending=False).to_csv(PROCESSED / "permutation_importance.csv", index=False)
print(importance.sort_values("importance_mean", ascending=False).to_string(index=False))