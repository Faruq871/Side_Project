import numpy as np
from sklearn.metrics import precision_recall_curve
from _common import split_data, load_model, get_scores, evaluate, PROCESSED, save_json

_, X_val, X_test, _, y_val, y_test = split_data()
model = load_model()
scores_val = get_scores(model, X_val)
precision, recall, thresholds = precision_recall_curve(y_val, scores_val)
beta = 2
f2 = (1 + beta**2) * precision[:-1] * recall[:-1] / (beta**2 * precision[:-1] + recall[:-1] + 1e-12)
best_idx = int(np.argmax(f2))
threshold = float(thresholds[best_idx])
scores_test = get_scores(model, X_test)
pred_test = (scores_test >= threshold).astype(int)
save_json({"threshold_f2": threshold, "validation_f2": float(f2[best_idx])}, PROCESSED / "optimal_threshold.json")
print("Selected threshold:", threshold, "| Validation F2:", round(float(f2[best_idx]), 4))
print("\nTest metrics:\n", evaluate(y_test, pred_test, scores_test))