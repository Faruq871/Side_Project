import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATASET_NAME = 'Forty Soybean Cultivars from Subsequent Harvests'
TARGET_HINT = 'GY'
PLOT_FILE = 'eda_Forty_Soybean_Cultivars_from_Subsequent_Harvests.png'

dataset = fetch_ucirepo(id=913)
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

df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
df = df.dropna(subset=[TARGET_COL])
print(f"Dataset: {DATASET_NAME} | Shape: {df.shape} | Target: {TARGET_COL}")
print(df.head())

num_eda = df.select_dtypes(include=[np.number]).columns.tolist()
print("\nNumeric Summary:")
print(df[num_eda].describe().T[["count", "mean", "std", "min", "50%", "max"]])
print("\nSkewness:")
print(df[num_eda].skew(numeric_only=True).round(3))

missing = df.isnull().sum()
missing = missing[missing > 0]
print("\nMissing Values:" if not missing.empty else "\nMissing Values: None")
if not missing.empty:
    print(pd.DataFrame({"count": missing, "pct": (missing / len(df) * 100).round(2)}))
print(f"Duplicate Rows: {df.duplicated().sum()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df[TARGET_COL], kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title(f"Target Distribution: {TARGET_COL}")
if len(num_eda) >= 2:
    sns.heatmap(df[num_eda[:12]].corr(), annot=len(num_eda) <= 8, cmap="coolwarm", fmt=".2f", ax=axes[1])
    axes[1].set_title("Correlation Matrix")
else:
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

id_like = [c for c in X.columns if c.lower() in ("id", "index", "subjectid") or (X[c].dtype == "object" and X[c].nunique() > 0.9 * len(X))]
if id_like and len(X.columns) > len(id_like):
    X = X.drop(columns=id_like)

for col in X.select_dtypes(include=["object"]).columns:
    converted = pd.to_numeric(X[col], errors="coerce")
    if converted.notnull().sum() >= 0.8 * X[col].notnull().sum():
        X[col] = converted

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ],
    remainder="drop",
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    "MLP Neural Net (DL)": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=600, early_stopping=len(X_train) > 50, random_state=42),
}

results = []
best_pipe = None
best_r2 = -1e9
n_splits = min(5, len(X_train))

for name, reg in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", reg)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    cv_r2 = np.nan
    if n_splits >= 2:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2, "CV_R2": cv_r2})
    if r2 > best_r2:
        best_r2 = r2
        best_pipe = pipe

res_df = pd.DataFrame(results).set_index("Model").round(4)
print("\nModel Comparison:")
print(res_df)

residuals = y_test - best_pipe.predict(X_test)
print(f"\nBest Model Residual Summary -> Mean: {residuals.mean():.4f}, Std: {residuals.std():.4f}, Max Abs: {residuals.abs().max():.4f}")

rf_pipe = Pipeline([("prep", preprocessor), ("model", models["Random Forest"])])
rf_pipe.fit(X_train, y_train)
feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False)
print("\nTop 10 Important Features:")
print(importances.head(10).round(4))
