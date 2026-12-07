import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from _common import split_data, build_preprocessor, MODELS, PROCESSED

X_train, _, _, y_train, _, _ = split_data()
estimators = {
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "SVC": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=250, class_weight="balanced", n_jobs=-1, random_state=42)
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"average_precision": "average_precision", "roc_auc": "roc_auc", "recall": "recall", "f1": "f1"}
results, pipelines = [], {}

for name, estimator in estimators.items():
    pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    results.append({"model": name, **{f"{metric}_mean": scores[f"test_{metric}"].mean() for metric in scoring}, **{f"{metric}_std": scores[f"test_{metric}"].std() for metric in scoring}})
    pipelines[name] = pipeline

result = pd.DataFrame(results).sort_values("average_precision_mean", ascending=False)
result.to_csv(PROCESSED / "model_comparison.csv", index=False)
best_name = result.iloc[0]["model"]
best_model = pipelines[best_name].fit(X_train, y_train)
joblib.dump(best_model, MODELS / "best_model.joblib")
(PROCESSED / "best_model.txt").write_text(best_name, encoding="utf-8")
print(result.to_string(index=False), "\nSelected model:", best_name)