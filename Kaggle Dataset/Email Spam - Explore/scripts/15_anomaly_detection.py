import pandas as pd
from sklearn.ensemble import IsolationForest
from _common import split_data, PROCESSED

X_train, _, X_test, y_train, _, y_test = split_data()
model = IsolationForest(n_estimators=300, contamination="auto", random_state=1, n_jobs=-1)
model.fit(X_train)
pred = model.predict(X_test)
result = pd.DataFrame({"actual_class": y_test.to_numpy(), "anomaly": (pred == -1).astype(int), "anomaly_score": -model.decision_function(X_test)})
result.to_csv(PROCESSED / "anomaly_detection_results.csv", index=False)
print("Anomaly rate:", round(result["anomaly"].mean(), 4))
print("\nClass distribution by anomaly status:\n", result.groupby("anomaly")["actual_class"].value_counts(normalize=True))
