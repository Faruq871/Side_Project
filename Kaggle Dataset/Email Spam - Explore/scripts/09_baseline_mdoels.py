import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB
from _common import split_data, evaluate, get_scores, PROCESSED

X_train, X_val, _, y_train, y_val, _ = split_data()
models = {"Dummy": DummyClassifier(strategy="most_frequent"), "MultinomialNB": MultinomialNB(), "ComplementNB": ComplementNB(), "BernoulliNB": BernoulliNB()}
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred, scores = model.predict(X_val), get_scores(model, X_val)
    results.append({"model": name, **evaluate(y_val, pred, scores)})

result = pd.DataFrame(results).sort_values("average_precision", ascending=False)
result.to_csv(PROCESSED / "baseline_results.csv", index=False)
print(result.to_string(index=False))
