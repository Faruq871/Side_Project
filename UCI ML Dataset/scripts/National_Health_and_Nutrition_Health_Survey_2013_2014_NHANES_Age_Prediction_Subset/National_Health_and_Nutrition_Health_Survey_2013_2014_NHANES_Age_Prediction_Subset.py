import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix

DATASET_NAME = 'National Health and Nutrition Health Survey 2013-2014 (NHANES) Age Prediction Subset'
TARGET_HINT = 'age_group'
PLOT_FILE = 'eda_National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset.png'

dataset = fetch_ucirepo(id=887)
X_raw = dataset.data.features.copy()
y_raw = dataset.data.targets.copy() if dataset.data.targets is not None else pd.DataFrame()
df = pd.concat([X_raw, y_raw], axis=1)
df.columns = [str(c).strip() for c in df.columns]
df = df.loc[:, ~df.columns.duplicated()]
df = df.replace(["?", "*", "NA", "N/A", "nan", "NaN", ""], np.nan)

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})

if TARGET_HINT in df.columns:
    TARGET_COL = TARGET_HINT
elif y_raw.shape[1] >= 1 and str(y_raw.columns[0]).strip() in df.columns:
    TARGET_COL = str(y_raw.columns[0]).strip()
else:
    TARGET_COL = df.columns[-1]

df = df.dropna(subset=[TARGET_COL])
print(f"Dataset: {DATASET_NAME} | Shape: {df.shape} | Target: {TARGET_COL}")
print(df.head())

print("\nData Types:")
print(df.dtypes)

num_eda = df.select_dtypes(include=[np.number]).columns.tolist()
cat_eda = df.select_dtypes(exclude=[np.number]).columns.tolist()
if num_eda:
    print("\nNumeric Summary:")
    print(df[num_eda].describe().T[["count", "mean", "std", "min", "50%", "max"]])
    print("\nSkewness (Numeric):")
    print(df[num_eda].skew(numeric_only=True).round(3))
if cat_eda:
    print("\nCategorical Summary:")
    print(df[cat_eda].describe().T)

missing = df.isnull().sum()
missing = missing[missing > 0]
if not missing.empty:
    print("\nMissing Values:")
    print(pd.DataFrame({"count": missing, "pct": (missing / len(df) * 100).round(2)}))
else:
    print("\nMissing Values: None")

print(f"Duplicate Rows: {df.duplicated().sum()}")
print("\nTarget Distribution:")
print(df[TARGET_COL].value_counts())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df[TARGET_COL].value_counts().head(20).plot(kind="bar", ax=axes[0], color="#4C72B0")
axes[0].set_title(f"Target Distribution: {TARGET_COL}")
axes[0].set_xlabel(TARGET_COL)
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=45)

num_plot_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
if len(num_plot_cols) >= 2:
    corr = df[num_plot_cols[:12]].corr()
    sns.heatmap(corr, annot=len(num_plot_cols) <= 8, cmap="coolwarm", fmt=".2f", ax=axes[1])
    axes[1].set_title("Feature Correlation Matrix")
else:
    axes[1].text(0.5, 0.5, "Insufficient numeric features for correlation", ha="center", va="center")
    axes[1].axis("off")

plt.tight_layout()
plt.savefig(PLOT_FILE, dpi=150)
plt.close()

df_clean = df.drop_duplicates().copy()
empty_cols = [c for c in df_clean.columns if c != TARGET_COL and df_clean[c].isnull().all()]
if empty_cols:
    df_clean = df_clean.drop(columns=empty_cols)

X = df_clean.drop(columns=[TARGET_COL])
y = df_clean[TARGET_COL]

id_like = [c for c in X.columns if c.lower() in ("id", "index", "case_id", "seqn", "pidnum", "subjectid", "user id") or (X[c].dtype == "object" and X[c].nunique() > 0.9 * len(X))]
if id_like and len(X.columns) > len(id_like):
    X = X.drop(columns=id_like)

for col in X.select_dtypes(include=["object"]).columns:
    converted = pd.to_numeric(X[col], errors="coerce")
    if converted.notnull().sum() >= 0.8 * X[col].notnull().sum():
        X[col] = converted

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

le = LabelEncoder()
y_enc = le.fit_transform(y.astype(str))
class_names = [str(c) for c in le.classes_]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ],
    remainder="drop",
)

min_cls = pd.Series(y_enc).value_counts().min()
test_size = 0.25 if len(X) < 50 else 0.2
stratify_arg = y_enc if (min_cls >= 2 and int(len(X) * test_size) >= len(class_names)) else None
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=test_size, random_state=42, stratify=stratify_arg)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    "MLP Neural Net (DL)": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=len(X_train) > 50, random_state=42),
}

results = []
best_pipe = None
best_f1 = -1.0
n_splits = min(5, int(pd.Series(y_train).value_counts().min()))

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    auc = np.nan
    if hasattr(pipe, "predict_proba"):
        try:
            probs = pipe.predict_proba(X_test)
            if len(class_names) == 2 and probs.shape[1] == 2:
                auc = roc_auc_score(y_test, probs[:, 1])
            elif len(np.unique(y_test)) > 2 and probs.shape[1] == len(class_names):
                auc = roc_auc_score(y_test, probs, multi_class="ovr", average="weighted", labels=np.arange(len(class_names)))
        except Exception:
            pass
    cv_mean = np.nan
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_mean = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()
    results.append({"Model": name, "Accuracy": acc, "Weighted_F1": f1, "ROC_AUC": auc, "CV_Accuracy": cv_mean})
    if f1 > best_f1:
        best_f1 = f1
        best_pipe = pipe

res_df = pd.DataFrame(results).set_index("Model").round(4)
print("\nModel Comparison:")
print(res_df)

best_pred = best_pipe.predict(X_test)
print("\nBest Model Classification Report:")
print(classification_report(y_test, best_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, best_pred))

rf_pipe = Pipeline([("prep", preprocessor), ("model", models["Random Forest"])])
rf_pipe.fit(X_train, y_train)
feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False)
print("\nTop 10 Important Features:")
print(importances.head(10).round(4))
