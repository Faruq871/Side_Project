import pandas as pd
import joblib
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from _common import split_data, build_preprocessor, MODELS, PROCESSED

X_train, _, _, y_train, _, _ = split_data()
pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", RandomForestClassifier(random_state=42, n_jobs=-1))])
params = {"model__n_estimators": randint(150, 450), "model__max_depth": [None, 5, 10, 15, 20], "model__min_samples_split": randint(2, 15), "model__min_samples_leaf": randint(1, 10), "model__max_features": ["sqrt", 0.5, 1.0], "model__class_weight": ["balanced", "balanced_subsample"]}
search = RandomizedSearchCV(pipeline, params, n_iter=15, scoring="average_precision", cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1, random_state=42, verbose=1)
search.fit(X_train, y_train)
joblib.dump(search.best_estimator_, MODELS / "tuned_model.joblib")
pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(PROCESSED / "hyperparameter_search.csv", index=False)
print("Best CV Average Precision:", search.best_score_)
print("Best parameters:", search.best_params_)