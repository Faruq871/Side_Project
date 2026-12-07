import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
from _common import split_data, build_preprocessor, get_scores, evaluate, PROCESSED

X_train, X_val, _, y_train, y_val, _ = split_data()
models = {
    "Unweighted": Pipeline([("preprocessor", build_preprocessor()), ("model", LogisticRegression(max_iter=2000))]),
    "ClassWeighted": Pipeline([("preprocessor", build_preprocessor()), ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    "RandomOversampling": ImbPipeline([("sampler", RandomOverSampler(random_state=42)), ("preprocessor", build_preprocessor()), ("model", LogisticRegression(max_iter=2000))])
}
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    scores = get_scores(model, X_val)
    results.append({"model": name, **evaluate(y_val, model.predict(X_val), scores)})

result = pd.DataFrame(results).sort_values("average_precision", ascending=False)
result.to_csv(PROCESSED / "imbalance_comparison.csv", index=False)
print(result.to_string(index=False))