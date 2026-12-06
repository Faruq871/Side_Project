import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from _common import split_data, load_model, get_scores, evaluate, PROCESSED, save_json

X_train, X_val, X_test, y_train, y_val, y_test = split_data()
model = load_model()
val_scores = get_scores(model, X_val)
precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
best_idx = np.argmax(f1)
threshold = float(thresholds[best_idx])
test_scores = get_scores(model, X_test)
test_pred = (test_scores >= threshold).astype(int)
save_json({"threshold": threshold, "validation_f1": float(f1[best_idx])}, PROCESSED / "optimal_threshold.json")

print("Optimal threshold:", threshold)
print("Validation F1:", round(float(f1[best_idx]), 4))
print("\nTest metrics:\n", pd.Series(evaluate(y_test, test_pred, test_scores)))
