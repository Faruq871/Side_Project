import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATASET_NAME = 'Productivity Prediction of Garment Employees'
TARGET_HINT = 'actual_productivity'
PLOT_FILE = 'eda_Productivity_Prediction_of_Garment_Employees.png'

dataset = fetch_ucirepo(id=597)
X_raw = dataset.data.features.copy()
y_raw = dataset.data.targets.copy() if dataset.data.targets is not None else pd.DataFrame()
df = pd.concat([X_raw, y_raw], axis=1)
df.columns = [str(c).strip() for c in df.columns]
df = df.loc[:, ~df.columns.duplicated()]
df = df.replace(["?", "*", "NA", "N/A", "nan", "NaN", ""], np.nan)

for col in df.select_dtypes(include=["object"]).columns:
    s = df[col].astype(str).str.strip().str.replace("$", "", regex=False).str.replace(",", "", regex=False)
    num_try = pd.to_numeric(s, errors="coerce")
    if num_try.notnull().sum() >= 0.8 * df[col].notnull().sum():
        df[col] = num_try
    else:
        df[col] = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})

date_cols = [c for c in df.columns if c.lower() in ("date", "timestamp")]
if date_cols:
    df[date_cols[0]] = pd.to_datetime(df[date_cols[0]], errors="coerce")
    df = df.sort_values(date_cols[0]).reset_index(drop=True)
    df["time_idx"] = np.arange(len(df))
    df["month"] = df[date_cols[0]].dt.month.fillna(0)
    df["dayofweek"] = df[date_cols[0]].dt.dayofweek.fillna(0)
    df = df.drop(columns=date_cols)

TARGET_COL = TARGET_HINT if TARGET_HINT in df.columns else df.select_dtypes(include=[np.number]).columns[-1]
df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

for lag in [1, 2, 3]:
    df[f"target_lag_{lag}"] = df[TARGET_COL].shift(lag)
df["target_roll_mean_3"] = df[TARGET_COL].shift(1).rolling(3).mean()
df["target_roll_std_3"] = df[TARGET_COL].shift(1).rolling(3).std()
df = df.dropna(subset=["target_lag_1", "target_lag_2", "target_lag_3"]).reset_index(drop=True)

print(f"Dataset: {DATASET_NAME} | Shape: {df.shape} | Forecast Target: {TARGET_COL}")
print(df.head())
print("\nSummary Statistics:")
print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]])

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]
id_like = [c for c in X.columns if X[c].dtype == "object" and X[c].nunique() > 0.9 * len(X)]
if id_like:
    X = X.drop(columns=id_like)

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ],
    remainder="drop",
)

split_idx = max(int(len(df) * 0.8), 1)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

models = {
    "Ridge Forecast": Ridge(alpha=1.0),
    "Random Forest Forecast": RandomForestRegressor(n_estimators=200, random_state=42),
    "HistGradientBoosting Forecast": HistGradientBoostingRegressor(random_state=42),
    "MLP Neural Net (DL)": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=600, random_state=42),
}

results = []
best_pred = None
best_rmse = 1e18

for name, reg in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", reg)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    denom = np.where(np.abs(y_test.values) > 1e-8, np.abs(y_test.values), np.nan)
    mape = float(np.nanmean(np.abs((y_test.values - y_pred) / denom)) * 100) if not np.all(np.isnan(denom)) else np.nan
    dir_acc = float(np.mean(np.sign(np.diff(y_test.values)) == np.sign(np.diff(y_pred))) * 100) if len(y_test) > 2 else np.nan
    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "MAPE(%)": mape, "R2": r2, "Dir_Acc(%)": dir_acc})
    if rmse < best_rmse:
        best_rmse = rmse
        best_pred = y_pred

res_df = pd.DataFrame(results).set_index("Model").round(4)
print("\nForecasting Model Comparison (Chronological Split):")
print(res_df)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(np.arange(len(y_test)), y_test.values, label="Actual", color="#4C72B0", linewidth=2)
ax.plot(np.arange(len(best_pred)), best_pred, label="Best Forecast", color="#DD8452", linestyle="--", linewidth=2)
ax.set_title(f"Forecast vs Actual: {TARGET_COL}")
ax.set_xlabel("Test Time Step")
ax.set_ylabel(TARGET_COL)
ax.legend()
plt.tight_layout()
plt.savefig(PLOT_FILE, dpi=150)
plt.close()
