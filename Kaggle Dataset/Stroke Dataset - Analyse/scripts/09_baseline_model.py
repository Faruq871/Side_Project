import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from _common import split_data, build_preprocessor, get_scores, evaluate, PROCESSED

X_train, X_val, _, y_train, y_val, _ = split_data()
models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)
}
results = []

for name, estimator in models.items():
    model = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
    model.fit(X_train, y_train)
    scores = get_scores(model, X_val)
    results.append({"model": name, **evaluate(y_val, model.predict(X_val), scores)})

result = pd.DataFrame(results).sort_values("average_precision", ascending=False)
result.to_csv(PROCESSED / "baseline_results.csv", index=False)
print(result.to_string(index=False))