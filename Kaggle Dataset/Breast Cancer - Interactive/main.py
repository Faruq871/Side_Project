
from pathlib import Path
import warnings
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu, chi2_contingency
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATASET_ID = "yasserh/breast-cancer-dataset"
TARGET = "diagnosis"
ID_COLUMN = "id"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "missing": "Median Imputation",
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


def normalize_dataset(df):
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    df = df.dropna(axis=1, how="all")

    target_column = next(
        (column for column in df.columns if column.lower() == TARGET),
        None
    )

    if target_column is None:
        raise ValueError("The dataset must contain a diagnosis column.")

    if target_column != TARGET:
        df = df.rename(columns={target_column: TARGET})

    id_column = next(
        (column for column in df.columns if column.lower() in ["id", "unnamed: 0"]),
        None
    )

    if id_column and id_column != ID_COLUMN:
        df = df.rename(columns={id_column: ID_COLUMN})

    labels = df[TARGET].astype(str).str.strip().str.upper()
    label_mapping = {
        "M": "Malignant",
        "MALIGNANT": "Malignant",
        "B": "Benign",
        "BENIGN": "Benign"
    }

    df[TARGET] = labels.map(label_mapping)

    if df[TARGET].isna().any():
        unknown = labels[df[TARGET].isna()].unique().tolist()
        raise ValueError(f"Unknown diagnosis labels found: {unknown}")

    for column in df.columns:
        if column not in [TARGET, ID_COLUMN]:
            converted = pd.to_numeric(df[column], errors="coerce")
            valid_ratio = converted.notna().mean()

            if valid_ratio >= 0.8:
                df[column] = converted

    return df


def load_dataset():
    local_files = list(RAW_DIR.glob("*.csv"))

    if local_files:
        print("\nLocal datasets:")

        for index, file in enumerate(local_files, 1):
            print(f"{index}. {file.name}")

        source = choose(
            "Select dataset source",
            ["Use Local Dataset", "Download from Kaggle"],
            "Use Local Dataset"
        )

        if source == "Use Local Dataset":
            index = ask_int("Dataset number", 1, 1, len(local_files))
            return normalize_dataset(pd.read_csv(local_files[index - 1]))

    print("\nDownloading dataset from Kaggle...")

    download_path = Path(kagglehub.dataset_download(DATASET_ID))
    csv_files = list(download_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")

    source = next(
        (file for file in csv_files if "breast" in file.name.lower()),
        csv_files[0]
    )

    destination = RAW_DIR / source.name
    destination.write_bytes(source.read_bytes())

    print(f"Dataset saved to {destination}")
    return normalize_dataset(pd.read_csv(destination))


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

    print("\nDiagnosis distribution:")
    print(df[TARGET].value_counts(dropna=False))

    print("\nDiagnosis proportions:")
    print(df[TARGET].value_counts(normalize=True, dropna=False).round(4))


def configure_preprocessing():
    title("PREPROCESSING CONFIGURATION")

    CONFIG["missing"] = choose(
        "Missing value handling",
        ["Median Imputation", "Mean Imputation", "Drop Rows"],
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

    strategy = "mean" if CONFIG["missing"] == "Mean Imputation" else "median"
    numeric_steps = [("imputer", SimpleImputer(strategy=strategy))]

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

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=False
    )


def get_feature_data(df):
    X = df.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    y = df[TARGET].copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    if X.empty:
        raise ValueError("No feature columns are available.")

    return X, y


def run_eda(df):
    title("EXPLORATORY DATA ANALYSIS")

    print("\nDataset preview:")
    print(df.head())

    print("\nNumerical summary:")
    print(df.select_dtypes(include=np.number).describe().T)

    print("\nMissing values:")
    print(df.isna().sum())

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=TARGET, order=["Benign", "Malignant"])
    plt.title("Diagnosis Distribution")
    save_figure("diagnosis_distribution.png")

    X, _ = get_feature_data(df)
    numeric = X.select_dtypes(include=np.number)

    if not numeric.empty:
        numeric.hist(figsize=(16, 12), bins=20)
        plt.suptitle("Feature Distributions")
        save_figure("feature_distributions.png")

        plt.figure(figsize=(14, 10))
        sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
        plt.title("Feature Correlation Matrix")
        save_figure("correlation_matrix.png")

        selected = numeric.columns[:6].tolist()
        plot_data = df[selected + [TARGET]].melt(
            id_vars=TARGET,
            var_name="Feature",
            value_name="Value"
        )

        plt.figure(figsize=(14, 7))
        sns.boxplot(data=plot_data, x="Feature", y="Value", hue=TARGET)
        plt.xticks(rotation=45)
        plt.title("Feature Values by Diagnosis")
        save_figure("feature_boxplots.png")


def adjust_pvalues(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def run_statistical_analysis(df):
    title("STATISTICAL ANALYSIS")

    data = df.dropna(subset=[TARGET])
    results = []

    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = data.select_dtypes(exclude=np.number).columns.tolist()

    for column in numeric_columns:
        if column == ID_COLUMN:
            continue

        benign = data.loc[data[TARGET] == "Benign", column].dropna()
        malignant = data.loc[data[TARGET] == "Malignant", column].dropna()

        if len(benign) and len(malignant):
            statistic, p_value = mannwhitneyu(
                benign,
                malignant,
                alternative="two-sided"
            )

            results.append({
                "Feature": column,
                "Test": "Mann-Whitney U",
                "Statistic": statistic,
                "P-Value": p_value
            })

    for column in categorical_columns:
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

    if not results:
        print("No suitable features were found for statistical testing.")
        return

    result = pd.DataFrame(results)
    result["Adjusted P-Value"] = adjust_pvalues(result["P-Value"].values)
    result = result.sort_values("Adjusted P-Value")

    result.to_csv(OUTPUT_DIR / "statistical_tests.csv", index=False)
    print(result.to_string(index=False))

    print("\nAdjusted p-values use the Benjamini-Hochberg procedure.")
    print("Statistical association does not establish causation.")


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ),
        "Support Vector Machine": SVC(
            probability=True,
            class_weight="balanced",
            random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }


def classification_menu(df):
    title("BREAST CANCER CLASSIFICATION")

    X, y = get_feature_data(df)

    if y.nunique() != 2:
        raise ValueError("Classification requires exactly two diagnosis classes.")

    print("\nTarget distribution:")
    print(y.value_counts())

    test_size = float(choose(
        "Test set proportion",
        ["0.20", "0.25", "0.30"],
        "0.20"
    ))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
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

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name in model_names:
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", models[name])
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)
        positive_index = list(pipeline.classes_).index("Malignant")
        positive_probabilities = probabilities[:, positive_index]

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=["Benign", "Malignant"]
        ).ravel()

        malignant_recall = recall_score(
            y_test,
            predictions,
            pos_label="Malignant",
            zero_division=0
        )

        malignant_precision = precision_score(
            y_test,
            predictions,
            pos_label="Malignant",
            zero_division=0
        )

        malignant_f1 = f1_score(
            y_test,
            predictions,
            pos_label="Malignant",
            zero_division=0
        )

        specificity = tn / (tn + fp) if (tn + fp) else 0

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Malignant Precision": malignant_precision,
            "Malignant Recall": malignant_recall,
            "Specificity": specificity,
            "F1": malignant_f1,
            "ROC-AUC": roc_auc_score(
                (y_test == "Malignant").astype(int),
                positive_probabilities
            ),
            "CV ROC-AUC Mean": cv_scores.mean(),
            "CV ROC-AUC Std": cv_scores.std()
        }

        results.append(metrics)
        fitted_models[name] = pipeline

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            labels=["Benign", "Malignant"],
            target_names=["Benign", "Malignant"],
            zero_division=0
        ))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=["Benign", "Malignant"],
            display_labels=["Benign", "Malignant"]
        )
        plt.title(f"{name} Confusion Matrix")
        save_figure(f"{name.lower().replace(' ', '_')}_confusion_matrix.png")

    comparison = pd.DataFrame(results)

    print("\nModel comparison:")
    print(comparison.sort_values("Malignant Recall", ascending=False).to_string(index=False))

    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    ranking = choose(
        "Select model ranking metric",
        ["Malignant Recall", "F1", "ROC-AUC", "Accuracy"],
        "Malignant Recall"
    )

    best_name = comparison.sort_values(ranking, ascending=False).iloc[0]["Model"]
    best_model = fitted_models[best_name]

    joblib.dump(best_model, OUTPUT_DIR / "best_breast_cancer_model.joblib")

    print(f"\nBest model by {ranking}: {best_name}")
    print("Model saved to outputs/best_breast_cancer_model.joblib")


def run_feature_importance(df):
    title("FEATURE IMPORTANCE")

    X, y = get_feature_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model_name = choose(
        "Select model",
        ["Logistic Regression", "Support Vector Machine", "Random Forest", "Extra Trees"],
        "Random Forest"
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("model", get_models()[model_name])
    ])

    pipeline.fit(X_train, y_train)

    importance = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc"
    )

    result = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": importance.importances_mean,
        "Standard Deviation": importance.importances_std
    }).sort_values("Importance", ascending=False)

    result.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    print(result.to_string(index=False))

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=result.head(15),
        x="Importance",
        y="Feature"
    )
    plt.title("Permutation Feature Importance")
    save_figure("feature_importance.png")


def run_clustering(df):
    title("UNSUPERVISED CLUSTERING")

    X, _ = get_feature_data(df)
    X = X.select_dtypes(include=np.number).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.shape[1] < 2:
        print("At least two numerical features are required.")
        return

    X = X.fillna(X.median())

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        for column in X.columns:
            q1, q3 = X[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            X[column] = X[column].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    scaled = StandardScaler().fit_transform(X)
    n_clusters = ask_int("Number of clusters", 2, 2, min(10, len(X) - 1))

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    score = silhouette_score(scaled, labels)
    print(f"Silhouette score: {score:.4f}")

    result = df.copy()
    result["Cluster"] = labels
    result.to_csv(OUTPUT_DIR / "breast_cancer_clusters.csv", index=False)

    coordinates = PCA(n_components=2).fit_transform(scaled)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=coordinates[:, 0],
        y=coordinates[:, 1],
        hue=labels,
        palette="tab10"
    )
    plt.title("K-Means Clustering (PCA Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    save_figure("clustering.png")

    print("\nCluster sizes:")
    print(pd.Series(labels).value_counts().sort_index())

    print("\nClustering is exploratory and does not replace the original diagnosis labels.")


def export_dataset(df):
    title("DATASET EXPORT")

    data = prepare_data(df)
    X, y = get_feature_data(data)

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    feature_names = preprocessor.get_feature_names_out()

    result = pd.DataFrame(
        transformed,
        columns=feature_names,
        index=data.index
    )

    result[TARGET] = y

    if ID_COLUMN in data.columns:
        result.insert(0, ID_COLUMN, data[ID_COLUMN])

    file_format = choose(
        "Export format",
        ["CSV", "Excel"],
        "CSV"
    )

    filename = input("Filename [breast_cancer_processed]: ").strip()
    filename = filename or "breast_cancer_processed"

    if file_format == "CSV":
        path = PROCESSED_DIR / f"{filename}.csv"
        result.to_csv(path, index=False)
    else:
        path = PROCESSED_DIR / f"{filename}.xlsx"
        result.to_excel(path, index=False)

    print(f"\nDataset exported: {path}")
    print(f"Rows: {result.shape[0]:,}")
    print(f"Columns: {result.shape[1]}")


def main():
    title("BREAST CANCER DATASET EXPLORER")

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
                "Classification and Model Comparison",
                "Feature Importance",
                "Unsupervised Clustering",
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

            elif action == "Classification and Model Comparison":
                classification_menu(prepare_data(df))

            elif action == "Feature Importance":
                run_feature_importance(prepare_data(df))

            elif action == "Unsupervised Clustering":
                run_clustering(prepare_data(df))

            elif action == "Export Processed Dataset":
                export_dataset(df)

            elif action == "Exit":
                print("\nThank you for using Breast Cancer Dataset Explorer.")
                break

        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
