import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from _common import split_data, load_model, get_scores, PROCESSED

_, X_val, _, _, y_val, _ = split_data()
model = load_model()
features = X_val.var().nlargest(min(100, X_val.shape[1])).index
baseline = average_precision_score(y_val, get_scores(model, X_val))
rng = np.random.default_rng(42)
results = []

for col in features:
    scores = []
    for _ in range(3):
        X_perm = X_val.copy()
        X_perm[col] = rng.permutation(X_perm[col].to_numpy())
        scores.append(baseline - average_precision_score(y_val, get_scores(model, X_perm)))
    results.append({"feature": col, "importance_mean": np.mean(scores), "importance_std": np.std(scores)})

result = pd.DataFrame(results).sort_values("importance_mean", ascending=False)
result.to_csv(PROCESSED / "permutation_importance.csv", index=False)
print(result.head(30).to_string(index=False))
