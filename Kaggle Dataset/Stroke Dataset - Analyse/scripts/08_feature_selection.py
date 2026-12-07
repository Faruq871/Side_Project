import pandas as pd
from sklearn.linear_model import LogisticRegression
from _common import split_data, build_preprocessor, PROCESSED

X_train, _, _, y_train, _, _ = split_data()
preprocessor = build_preprocessor()
X_transformed = preprocessor.fit_transform(X_train)
feature_names = preprocessor.get_feature_names_out()
model = LogisticRegression(penalty="l1", solver="saga", class_weight="balanced", max_iter=5000, random_state=42)
model.fit(X_transformed, y_train)
result = pd.DataFrame({"feature": feature_names, "coefficient": model.coef_[0]})
result["importance"] = result["coefficient"].abs()
result["selected"] = result["importance"] > 1e-8
result.sort_values("importance", ascending=False).to_csv(PROCESSED / "l1_feature_selection.csv", index=False)
print(result.sort_values("importance", ascending=False).to_string(index=False))
print("\nSelected features:", result["selected"].sum())