import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from _common import split_data, evaluate, get_scores, PROCESSED

X_train, X_val, _, y_train, y_val, _ = split_data()
transformer = TfidfTransformer()
Xtr, Xv = transformer.fit_transform(X_train), transformer.transform(X_val)
models = {"TFIDF_MultinomialNB": MultinomialNB(), "TFIDF_LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced")}
results = []

for name, model in models.items():
    model.fit(Xtr, y_train)
    results.append({"model": name, **evaluate(y_val, model.predict(Xv), get_scores(model, Xv))})

result = pd.DataFrame(results).sort_values("average_precision", ascending=False)
result.to_csv(PROCESSED / "tfidf_results.csv", index=False)
print(result.to_string(index=False))
