import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from _common import split_data, load_model, get_scores, MODELS, PROCESSED

X_train, _, X_test, y_train, _, y_test = split_data()
base_model = load_model()
calibrated = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=5)
calibrated.fit(X_train, y_train)
joblib_path = MODELS / "calibrated_model.joblib"
import joblib
joblib.dump(calibrated, joblib_path)

raw_scores = get_scores(base_model, X_test)
calibrated_scores = calibrated.predict_proba(X_test)[:, 1]
results = pd.DataFrame([
    {"model": "Original", "brier_score": brier_score_loss(y_test, raw_scores), "log_loss": log_loss(y_test, raw_scores)},
    {"model": "Calibrated", "brier_score": brier_score_loss(y_test, calibrated_scores), "log_loss": log_loss(y_test, calibrated_scores)}
])
results.to_csv(PROCESSED / "calibration_results.csv", index=False)

for name, scores in [("Original", raw_scores), ("Calibrated", calibrated_scores)]:
    fraction, mean_predicted = calibration_curve(y_test, scores, n_bins=10, strategy="quantile")
    plt.plot(mean_predicted, fraction, marker="o", label=name)

plt.plot([0, 1], [0, 1], "--", label="Perfect Calibration")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Positive Fraction")
plt.title("Probability Calibration")
plt.legend()
plt.tight_layout()
plt.savefig(PROCESSED / "calibration_curve.png", dpi=150)
plt.close()
print(results.to_string(index=False))