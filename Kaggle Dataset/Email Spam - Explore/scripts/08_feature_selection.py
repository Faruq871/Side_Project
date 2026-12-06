from sklearn.feature_selection import SelectKBest, chi2
from _common import split_data, PROCESSED

X_train, _, _, y_train, _, _ = split_data()
selector = SelectKBest(score_func=chi2, k=min(100, X_train.shape[1]))
selector.fit(X_train, y_train)
scores = selector.scores_
result = __import__("pandas").DataFrame({"feature": X_train.columns, "chi2_score": scores, "selected": selector.get_support()})
result.sort_values("chi2_score", ascending=False).to_csv(PROCESSED / "chi2_feature_selection.csv", index=False)
print(result.sort_values("chi2_score", ascending=False).head(30).to_string(index=False))
