import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, precision_recall_curve
from _common import split_data, load_model, get_scores, evaluate, PROCESSED

_, _, X_test, _, _, y_test = split_data()
model = load_model()
scores = get_scores(model, X_test)
pred = (scores >= 0.5).astype(int)
print("Selected model:", (PROCESSED / "best_model.txt").read_text())
print(json.dumps(evaluate(y_test, pred, scores), indent=4))
print("\nClassification report:\n", classification_report(y_test, pred, zero_division=0))

sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues")
plt.title("Test Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(PROCESSED / "confusion_matrix.png", dpi=150)
plt.close()

fpr, tpr, _ = roc_curve(y_test, scores)
plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0, 1], [0, 1], "--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(PROCESSED / "roc_curve.png", dpi=150)
plt.close()

precision, recall, _ = precision_recall_curve(y_test, scores)
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.tight_layout()
plt.savefig(PROCESSED / "precision_recall_curve.png", dpi=150)
plt.close()