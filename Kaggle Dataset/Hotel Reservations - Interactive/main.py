
from pathlib import Path
import warnings
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, ConfusionMatrixDisplay,
    silhouette_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATASET_ID = "ahsan81/hotel-reservations-classification-dataset"
TARGET = "booking_status"
ID_COLUMN = "Booking_ID"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "missing": "Median / Mode Imputation",
    "duplicates": "Remove Duplicates",
    "outliers": "Keep Outliers",
    "encoding": "One-Hot Encoding",
    "scaling": "StandardScaler"
}


def title(text):
    print(f"\n{text}\n")


def choose(prompt, options, default=None):
    print(f"\n{prompt}")
    for index, option in enumerate(options, 1):
        suffix = " (default)" if option == default else ""
        print(f"{index}. {option}{suffix}")

    while True:
        value = input("Select an option: ").strip()

        if not value and default:
            return default

        if value.isdigit() and 1 <= int(value) <= len(options):
            return options[int(value) - 1]

        print("Invalid selection. Try again.")


def ask_int(prompt, default, minimum=1, maximum=None):
    while True:
        value = input(f"{prompt} [{default}]: ").strip()

        if not value:
            return default

        try:
            number = int(value)
            if number >= minimum and (maximum is None or number <= maximum):
                return number
        except ValueError:
            pass

        print("Enter a valid integer.")


def save_figure(filename):
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"Saved: {path}")


def load_dataset():
    local_files = list(RAW_DIR.glob("*.csv"))

    if local_files:
        print("\nLocal datasets:")
        for index, file in enumerate(local_files, 1):
            print(f"{index}. {file.name}")

        choice = choose("Select dataset source", ["Use Local Dataset", "Download from Kaggle"])

        if choice == "Use Local Dataset":
            index = ask_int("Dataset number", 1, 1, len(local_files))
            return pd.read_csv(local_files[index - 1])

    print("\nDownloading dataset from Kaggle...")

    download_path = Path(kagglehub.dataset_download(DATASET_ID))
    csv_files = list(download_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")

    source = next(
        (file for file in csv_files if "hotel" in file.name.lower()),
        csv_files[0]
    )

    destination = RAW_DIR / source.name
    destination.write_bytes(source.read_bytes())

    print(f"Dataset saved to {destination}")
    return pd.read_csv(destination)


def profile_dataset(df):
    title("DATASET PROFILING")

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print("\nColumn information:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False))

    print(f"\nDuplicate rows: {df.duplicated().sum():,}")

    print("\nDescriptive statistics:")
    print(df.describe(include="all").T)

    if TARGET in df.columns:
        print("\nTarget distribution:")
        print(df[TARGET].value_counts(dropna=False))

        print("\nTarget proportions:")
        print(df[TARGET].value_counts(normalize=True).round(4))


def configure_preprocessing():
    title("PREPROCESSING CONFIGURATION")

    CONFIG["missing"] = choose(
        "Missing value handling",
        ["Median / Mode Imputation", "Mean / Mode Imputation", "Drop Rows"],
        CONFIG["missing"]
    )

    CONFIG["duplicates"] = choose(
        "Duplicate handling",
        ["Remove Duplicates", "Keep Duplicates"],
        CONFIG["duplicates"]
    )

    CONFIG["outliers"] = choose(
        "Outlier handling",
        ["Keep Outliers", "Cap at 1.5 IQR"],
        CONFIG["outliers"]
    )

    CONFIG["encoding"] = choose(
        "Categorical encoding",
        ["One-Hot Encoding", "Ordinal Encoding"],
        CONFIG["encoding"]
    )

    CONFIG["scaling"] = choose(
        "Numerical scaling",
        ["StandardScaler", "MinMaxScaler", "No Scaling"],
        CONFIG["scaling"]
    )

    print("\nPreprocessing configuration updated.")


def prepare_data(df):
    data = df.copy()

    if CONFIG["duplicates"] == "Remove Duplicates":
        data = data.drop_duplicates()

    if CONFIG["missing"] == "Drop Rows":
        data = data.dropna()

    return data


class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def build_preprocessor(X):
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_strategy = (
        "mean" if CONFIG["missing"] == "Mean / Mode Imputation" else "median"
    )

    numeric_steps = [("imputer", SimpleImputer(strategy=numeric_strategy))]

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        numeric_steps.append(("outlier_cap", IQRClipper()))

    if CONFIG["scaling"] == "StandardScaler":
        numeric_steps.append(("scaler", StandardScaler()))
    elif CONFIG["scaling"] == "MinMaxScaler":
        numeric_steps.append(("scaler", MinMaxScaler()))

    if CONFIG["encoding"] == "One-Hot Encoding":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", encoder)
    ])

    transformers = []

    if numeric_columns:
        transformers.append((
            "numeric",
            Pipeline(numeric_steps),
            numeric_columns
        ))

    if categorical_columns:
        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )


def run_eda(df):
    title("EXPLORATORY DATA ANALYSIS")

    print("\nDataset preview:")
    print(df.head())

    print("\nNumerical summary:")
    print(df.describe().T)

    print("\nMissing values:")
    print(df.isna().sum())

    if TARGET in df.columns:
        plt.figure(figsize=(7, 4))
        sns.countplot(data=df, x=TARGET)
        plt.title("Booking Status Distribution")
        save_figure("booking_status_distribution.png")

    numeric = df.select_dtypes(include=np.number).drop(
        columns=[ID_COLUMN], errors="ignore"
    )

    if not numeric.empty:
        numeric.hist(figsize=(15, 10), bins=25)
        plt.suptitle("Numerical Feature Distributions")
        save_figure("numerical_distributions.png")

        plt.figure(figsize=(12, 8))
        sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
        plt.title("Correlation Matrix")
        save_figure("correlation_matrix.png")

    categorical = df.select_dtypes(exclude=np.number).columns.tolist()
    categorical = [column for column in categorical if column not in [TARGET, ID_COLUMN]]

    for column in categorical[:5]:
        plt.figure(figsize=(9, 4))
        order = df[column].value_counts().head(10).index
        sns.countplot(data=df, y=column, order=order)
        plt.title(f"{column} Distribution")
        save_figure(f"{column}_distribution.png")


def run_statistical_analysis(df):
    title("STATISTICAL ANALYSIS")

    if TARGET not in df.columns:
        print("Target column not found.")
        return

    data = df.dropna(subset=[TARGET])
    classes = data[TARGET].unique()

    if len(classes) != 2:
        print("Binary target variable required.")
        return

    results = []

    for column in data.select_dtypes(include=np.number).columns:
        if column == ID_COLUMN:
            continue

        group_a = data.loc[data[TARGET] == classes[0], column].dropna()
        group_b = data.loc[data[TARGET] == classes[1], column].dropna()

        if len(group_a) and len(group_b):
            statistic, p_value = mannwhitneyu(group_a, group_b)
            results.append({
                "Feature": column,
                "Test": "Mann-Whitney U",
                "Statistic": statistic,
                "P-Value": p_value
            })

    for column in data.select_dtypes(exclude=np.number).columns:
        if column in [TARGET, ID_COLUMN]:
            continue

        table = pd.crosstab(data[column], data[TARGET])

        if table.shape[0] > 1 and table.shape[1] > 1:
            statistic, p_value, _, _ = chi2_contingency(table)
            results.append({
                "Feature": column,
                "Test": "Chi-Square",
                "Statistic": statistic,
                "P-Value": p_value
            })

    result = pd.DataFrame(results).sort_values("P-Value")
    result.to_csv(OUTPUT_DIR / "statistical_tests.csv", index=False)

    print(result.to_string(index=False))
    print("\nA small p-value indicates evidence of a statistical association.")
    print("Statistical association does not establish causation.")


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }


def prepare_classification_data(df):
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    data = df.dropna(subset=[TARGET]).copy()
    X = data.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    y = data[TARGET].astype(str).str.strip()

    if y.nunique() != 2:
        raise ValueError("Classification requires exactly two target classes.")

    return X, y


def classification_menu(df):
    title("CANCELLATION PREDICTION")

    X, y = prepare_classification_data(df)

    print("\nTarget distribution:")
    print(y.value_counts())

    test_size = float(choose(
        "Test set proportion",
        ["0.20", "0.25", "0.30"],
        "0.20"
    ))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    models = get_models()

    selected = choose(
        "Select classification model",
        ["Compare All Models"] + list(models.keys()),
        "Compare All Models"
    )

    model_names = list(models) if selected == "Compare All Models" else [selected]
    results = []
    fitted_models = {}

    positive_label = "Canceled" if "Canceled" in y.unique() else sorted(y.unique())[1]

    for name in model_names:
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", models[name])
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)
        positive_index = list(pipeline.classes_).index(positive_label)
        positive_probabilities = probabilities[:, positive_index]

        y_binary = (y_test == positive_label).astype(int)
        prediction_binary = (predictions == positive_label).astype(int)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_binary, prediction_binary, zero_division=0),
            "Recall": recall_score(y_binary, prediction_binary, zero_division=0),
            "F1": f1_score(y_binary, prediction_binary, zero_division=0),
            "ROC-AUC": roc_auc_score(y_binary, positive_probabilities)
        }

        results.append(metrics)
        fitted_models[name] = pipeline

        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=pipeline.classes_,
            xticks_rotation="vertical"
        )
        plt.title(f"{name} Confusion Matrix")
        save_figure(f"{name.lower().replace(' ', '_')}_confusion_matrix.png")

    comparison = pd.DataFrame(results).sort_values("F1", ascending=False)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\nModel comparison:")
    print(comparison.to_string(index=False))

    best_name = comparison.iloc[0]["Model"]
    joblib.dump(
        fitted_models[best_name],
        OUTPUT_DIR / "best_hotel_reservation_model.joblib"
    )

    print(f"\nBest model by F1-score: {best_name}")
    print("Model saved successfully.")


def run_clustering(df):
    title("BOOKING SEGMENTATION")

    X = df.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    X = X.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)

    if X.empty:
        print("No numerical features available.")
        return

    X = X.fillna(X.median())

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        for column in X.columns:
            q1, q3 = X[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            X[column] = X[column].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    scaled = StandardScaler().fit_transform(X)
    n_clusters = ask_int("Number of clusters", 3, 2, min(10, len(X) - 1))

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    print(f"Silhouette score: {silhouette_score(scaled, labels):.4f}")

    result = df.copy()
    result["Cluster"] = labels
    result.to_csv(OUTPUT_DIR / "booking_segments.csv", index=False)

    coordinates = PCA(n_components=2).fit_transform(scaled)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=coordinates[:, 0],
        y=coordinates[:, 1],
        hue=labels,
        palette="tab10"
    )
    plt.title("Booking Segmentation")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    save_figure("booking_segmentation.png")

    print("\nCluster sizes:")
    print(pd.Series(labels).value_counts().sort_index())


def run_feature_importance(df):
    title("FEATURE IMPORTANCE")

    X, y = prepare_classification_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model_name = choose(
        "Select model",
        ["Random Forest", "Extra Trees", "Logistic Regression"],
        "Random Forest"
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("model", get_models()[model_name])
    ])

    pipeline.fit(X_train, y_train)

    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="f1"
    )

    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": result.importances_mean,
        "Standard Deviation": result.importances_std
    }).sort_values("Importance", ascending=False)

    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    print(importance.to_string(index=False))

    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=importance.head(15),
        x="Importance",
        y="Feature"
    )
    plt.title("Permutation Feature Importance")
    save_figure("feature_importance.png")


def export_dataset(df):
    title("DATASET EXPORT")

    data = prepare_data(df)

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        for column in data.select_dtypes(include=np.number).columns:
            q1, q3 = data[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            data[column] = data[column].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    file_format = choose("Export format", ["CSV", "Excel"], "CSV")
    filename = input("Filename [hotel_reservations_processed]: ").strip()
    filename = filename or "hotel_reservations_processed"

    if file_format == "CSV":
        path = PROCESSED_DIR / f"{filename}.csv"
        data.to_csv(path, index=False)
    else:
        path = PROCESSED_DIR / f"{filename}.xlsx"
        data.to_excel(path, index=False)

    print(f"\nDataset exported: {path}")


def main():
    title("HOTEL RESERVATIONS DATASET EXPLORER")

    try:
        df = load_dataset()
    except Exception as error:
        print(f"Dataset loading failed: {error}")
        return

    print(f"\nDataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns.")

    while True:
        action = choose(
            "Main Menu",
            [
                "Dataset Profiling",
                "Configure Preprocessing",
                "Exploratory Data Analysis",
                "Statistical Analysis",
                "Cancellation Prediction and Model Comparison",
                "Booking Segmentation",
                "Feature Importance",
                "Export Processed Dataset",
                "Exit"
            ],
            "Dataset Profiling"
        )

        try:
            if action == "Dataset Profiling":
                profile_dataset(df)

            elif action == "Configure Preprocessing":
                configure_preprocessing()

            elif action == "Exploratory Data Analysis":
                run_eda(prepare_data(df))

            elif action == "Statistical Analysis":
                run_statistical_analysis(prepare_data(df))

            elif action == "Cancellation Prediction and Model Comparison":
                classification_menu(prepare_data(df))

            elif action == "Booking Segmentation":
                run_clustering(prepare_data(df))

            elif action == "Feature Importance":
                run_feature_importance(prepare_data(df))

            elif action == "Export Processed Dataset":
                export_dataset(df)

            elif action == "Exit":
                print("\nThank you for using the application.")
                break

        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
