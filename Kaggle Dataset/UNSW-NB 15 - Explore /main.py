
from pathlib import Path
import re
import shutil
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    silhouette_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATASET_ID = "mrwellsdavid/unsw-nb15"
BINARY_TARGET = "label"
MULTICLASS_TARGET = "attack_cat"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "missing": "Median / Mode Imputation",
    "duplicates": "Keep Duplicates",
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
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.loc[:, ~df.columns.str.startswith("unnamed:")]

    if BINARY_TARGET not in df.columns:
        raise ValueError("The CSV must contain a 'label' column.")

    raw_label = df[BINARY_TARGET]
    numeric_label = pd.to_numeric(raw_label, errors="coerce")

    if numeric_label.notna().all():
        df[BINARY_TARGET] = numeric_label
    else:
        label_mapping = {
            "normal": 0,
            "benign": 0,
            "attack": 1,
            "malicious": 1
        }
        df[BINARY_TARGET] = (
            raw_label.astype(str).str.strip().str.lower().map(label_mapping)
        )

    if df[BINARY_TARGET].isna().any():
        raise ValueError("Unknown or missing values were found in 'label'.")

    if not df[BINARY_TARGET].isin([0, 1]).all():
        raise ValueError("The 'label' column must contain only 0 and 1.")

    df[BINARY_TARGET] = df[BINARY_TARGET].astype("int8")

    if MULTICLASS_TARGET in df.columns:
        category = df[MULTICLASS_TARGET].astype("string").str.strip()
        category = category.replace({
            "": pd.NA,
            "-": pd.NA,
            "nan": pd.NA,
            "none": pd.NA,
            "null": pd.NA
        })

        category_map = {
            "normal": "Normal",
            "analysis": "Analysis",
            "backdoors": "Backdoors",
            "dos": "DoS",
            "exploits": "Exploits",
            "fuzzers": "Fuzzers",
            "generic": "Generic",
            "reconnaissance": "Reconnaissance",
            "shellcode": "Shellcode",
            "worms": "Worms"
        }

        normalized = category.str.lower().map(category_map)
        category = normalized.fillna(category)

        category = category.mask(df[BINARY_TARGET] == 0, "Normal")
        category = category.mask(
            (df[BINARY_TARGET] == 1) & category.isna(),
            "Unknown"
        )

        df[MULTICLASS_TARGET] = category.fillna("Unknown").astype(str)

    for column in df.columns:
        if column in [BINARY_TARGET, MULTICLASS_TARGET]:
            continue

        if df[column].dtype == "object" or isinstance(
            df[column].dtype, pd.StringDtype
        ):
            converted = pd.to_numeric(df[column], errors="coerce")

            if converted.notna().mean() >= 0.95:
                df[column] = converted

    return df.replace([np.inf, -np.inf], np.nan)


def is_labelled_csv(path):
    try:
        columns = {
            str(column).strip().lower()
            for column in pd.read_csv(path, nrows=0).columns
        }
        return BINARY_TARGET in columns
    except Exception:
        return False


def find_labelled_files(folder):
    return sorted(
        path for path in Path(folder).rglob("*.csv")
        if is_labelled_csv(path)
    )


def identify_partitions(files):
    training_file = None
    testing_file = None

    for file in files:
        name = re.sub(r"[^a-z0-9]", "", file.stem.lower())

        if "training" in name or name.endswith("train"):
            training_file = file
        elif "testing" in name or name.endswith("test"):
            testing_file = file

    if training_file and testing_file and training_file != testing_file:
        return training_file, testing_file

    return None, None


def cache_downloaded_files(files):
    cached = []

    for source in files:
        destination = RAW_DIR / source.name

        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)

        cached.append(destination)

    return cached


def read_dataset_file(path):
    return normalize_dataset(pd.read_csv(path, low_memory=False))


def load_dataset():
    files = find_labelled_files(RAW_DIR)

    if files:
        source = choose(
            "Select dataset source",
            ["Use Local Dataset", "Download from Kaggle"],
            "Use Local Dataset"
        )
    else:
        source = "Download from Kaggle"

    if source == "Download from Kaggle":
        print("\nDownloading dataset from Kaggle...")
        download_path = Path(kagglehub.dataset_download(DATASET_ID))
        files = find_labelled_files(download_path)
        files = cache_downloaded_files(files)

    if not files:
        raise FileNotFoundError(
            "No labelled CSV files were found. "
            "The loader requires a CSV with a 'label' column and a header row."
        )

    training_file, testing_file = identify_partitions(files)

    if training_file and testing_file:
        print(f"\nTraining file: {training_file.name}")
        print(f"Testing file: {testing_file.name}")

        train_df = read_dataset_file(training_file)
        test_df = read_dataset_file(testing_file)

        print(f"Training rows: {len(train_df):,}")
        print(f"Testing rows: {len(test_df):,}")

        print("\nTraining label distribution:")
        print(train_df[BINARY_TARGET].value_counts().sort_index())

        print("\nTesting label distribution:")
        print(test_df[BINARY_TARGET].value_counts().sort_index())

        combined = pd.concat(
            [train_df, test_df],
            ignore_index=True,
            sort=False
        )

        return combined, train_df, test_df

    if len(files) == 1:
        selected_file = files[0]
    else:
        print("\nAvailable labelled CSV files:")
        for index, file in enumerate(files, 1):
            print(f"{index}. {file.name}")

        index = ask_int("Select one dataset file", 1, 1, len(files))
        selected_file = files[index - 1]

    print(f"\nSelected file: {selected_file.name}")

    df = read_dataset_file(selected_file)
    return df, None, None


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

    print("\nNumerical descriptive statistics:")
    print(df.describe().T)

    print("\nBinary label distribution:")
    print(df[BINARY_TARGET].value_counts().sort_index())

    print("\nBinary label proportions:")
    print(df[BINARY_TARGET].value_counts(normalize=True).sort_index().round(4))

    if MULTICLASS_TARGET in df.columns:
        print("\nAttack category distribution:")
        print(df[MULTICLASS_TARGET].value_counts())


def configure_preprocessing():
    title("PREPROCESSING CONFIGURATION")

    CONFIG["missing"] = choose(
        "Missing value handling",
        ["Median / Mode Imputation", "Mean / Mode Imputation", "Drop Rows"],
        CONFIG["missing"]
    )

    CONFIG["duplicates"] = choose(
        "Duplicate handling",
        ["Keep Duplicates", "Remove Duplicates"],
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
        return np.clip(
            np.asarray(X, dtype=float),
            self.lower_,
            self.upper_
        )


def build_preprocessor(X):
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=np.number).columns.tolist()

    strategy = (
        "mean"
        if CONFIG["missing"] == "Mean / Mode Imputation"
        else "median"
    )

    numeric_steps = [
        ("imputer", SimpleImputer(strategy=strategy))
    ]

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        numeric_steps.append(("outlier_cap", IQRClipper()))

    if CONFIG["scaling"] == "StandardScaler":
        numeric_steps.append(("scaler", StandardScaler()))
    elif CONFIG["scaling"] == "MinMaxScaler":
        numeric_steps.append(("scaler", MinMaxScaler()))

    if CONFIG["encoding"] == "One-Hot Encoding":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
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
        remainder="drop"
    )


def get_feature_data(df, target):
    excluded = ["id", "srcip", "dstip", BINARY_TARGET, MULTICLASS_TARGET]

    X = df.drop(columns=excluded, errors="ignore")
    y = df[target].copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    if X.empty:
        raise ValueError("No usable feature columns were found.")

    return X, y


def get_train_test_data(df, target, train_df=None, test_df=None):
    use_partitions = False

    if train_df is not None and test_df is not None:
        choice = choose(
            "Evaluation strategy",
            ["Use Provided Train/Test Partitions", "Create Random Stratified Split"],
            "Use Provided Train/Test Partitions"
        )
        use_partitions = choice == "Use Provided Train/Test Partitions"

    if use_partitions:
        training = prepare_data(train_df)
        testing = prepare_data(test_df)

        training = training.dropna(subset=[target])
        testing = testing.dropna(subset=[target])

        X_train, y_train = get_feature_data(training, target)
        X_test, y_test = get_feature_data(testing, target)

    else:
        data = prepare_data(df)
        data = data.dropna(subset=[target])

        X, y = get_feature_data(data, target)

        test_size = float(choose(
            "Test set proportion",
            ["0.20", "0.25", "0.30"],
            "0.20"
        ))

        if y.value_counts().min() < 2:
            raise ValueError(
                "At least two records per class are required for stratified splitting."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=y
        )

    empty_columns = X_train.columns[X_train.isna().all()].tolist()
    X_train = X_train.drop(columns=empty_columns)
    X_test = X_test.drop(columns=empty_columns, errors="ignore")
    X_test = X_test.reindex(columns=X_train.columns)

    if X_train.empty:
        raise ValueError("No usable features remain after removing empty columns.")

    if set(y_test.unique()) - set(y_train.unique()):
        raise ValueError("The test set contains classes that are absent from training.")

    return X_train, X_test, y_train, y_test


def run_eda(df):
    title("EXPLORATORY DATA ANALYSIS")

    print("\nDataset preview:")
    print(df.head())

    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False))

    print("\nNumerical summary:")
    print(df.select_dtypes(include=np.number).describe().T)

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=BINARY_TARGET)
    plt.title("Normal vs Attack Traffic")
    plt.xlabel("Label (0 = Normal, 1 = Attack)")
    save_figure("binary_label_distribution.png")

    if MULTICLASS_TARGET in df.columns:
        category_counts = df[MULTICLASS_TARGET].value_counts()

        plt.figure(figsize=(10, 5))
        sns.barplot(
            x=category_counts.values,
            y=category_counts.index
        )
        plt.title("Attack Category Distribution")
        plt.xlabel("Number of Records")
        save_figure("attack_category_distribution.png")

    excluded = [
        "id", "srcip", "dstip",
        BINARY_TARGET, MULTICLASS_TARGET
    ]

    numeric = df.drop(columns=excluded, errors="ignore")
    numeric = numeric.select_dtypes(include=np.number)

    if not numeric.empty:
        sample = numeric.sample(
            n=min(50000, len(numeric)),
            random_state=42
        )

        sample.hist(figsize=(15, 10), bins=30)
        plt.suptitle("Numerical Feature Distributions")
        save_figure("numerical_distributions.png")

        plt.figure(figsize=(13, 10))
        sns.heatmap(
            sample.corr(),
            cmap="coolwarm",
            center=0
        )
        plt.title("Numerical Feature Correlation")
        save_figure("correlation_matrix.png")

    for column in ["proto", "service", "state"]:
        if column in df.columns:
            counts = df[column].value_counts().head(15)

            plt.figure(figsize=(9, 5))
            sns.barplot(x=counts.values, y=counts.index)
            plt.title(f"{column.title()} Distribution")
            save_figure(f"{column}_distribution.png")


def adjust_pvalues(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]

    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.clip(adjusted_sorted, 0, 1)
    return adjusted


def run_statistical_analysis(df):
    title("STATISTICAL ANALYSIS")

    data = df.dropna(subset=[BINARY_TARGET])

    if len(data) > 100000:
        data = data.sample(n=100000, random_state=42)
        print("Statistical tests use a random sample of 100,000 records.")

    results = []

    excluded = [
        "id", "srcip", "dstip",
        BINARY_TARGET, MULTICLASS_TARGET
    ]

    numeric_columns = [
        column for column in data.select_dtypes(include=np.number).columns
        if column not in excluded
    ]

    categorical_columns = [
        column for column in data.select_dtypes(exclude=np.number).columns
        if column not in excluded
    ]

    for column in numeric_columns:
        normal = data.loc[data[BINARY_TARGET] == 0, column].dropna()
        attack = data.loc[data[BINARY_TARGET] == 1, column].dropna()

        if len(normal) and len(attack):
            statistic, p_value = mannwhitneyu(
                normal,
                attack,
                alternative="two-sided"
            )

            results.append({
                "Feature": column,
                "Test": "Mann-Whitney U",
                "Statistic": statistic,
                "P-Value": p_value
            })

    for column in categorical_columns:
        table = pd.crosstab(data[column], data[BINARY_TARGET])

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
            solver="saga",
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }


def classification_menu(df, target, train_df=None, test_df=None):
    title("NETWORK INTRUSION CLASSIFICATION")

    X_train, X_test, y_train, y_test = get_train_test_data(
        df,
        target,
        train_df,
        test_df
    )

    print(f"\nTraining rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")
    print(f"Features: {X_train.shape[1]}")

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    models = get_models()

    selected = choose(
        "Select classification model",
        ["Compare All Models"] + list(models.keys()),
        "Compare All Models"
    )

    model_names = list(models) if selected == "Compare All Models" else [selected]
    results = []
    fitted_models = {}

    for name in model_names:
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", models[name])
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Balanced Accuracy": balanced_accuracy_score(y_test, predictions)
        }

        if target == BINARY_TARGET:
            probabilities = pipeline.predict_proba(X_test)
            positive_index = list(pipeline.classes_).index(1)
            attack_probabilities = probabilities[:, positive_index]

            tn, fp, fn, tp = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            ).ravel()

            metrics.update({
                "Attack Precision": precision_score(
                    y_test, predictions, pos_label=1, zero_division=0
                ),
                "Attack Recall": recall_score(
                    y_test, predictions, pos_label=1, zero_division=0
                ),
                "Specificity": tn / (tn + fp) if (tn + fp) else 0,
                "F1": f1_score(
                    y_test, predictions, pos_label=1, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(y_test, attack_probabilities),
                "PR-AUC": average_precision_score(y_test, attack_probabilities)
            })

        else:
            metrics.update({
                "Precision Macro": precision_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "Recall Macro": recall_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "F1 Macro": f1_score(
                    y_test, predictions, average="macro", zero_division=0
                )
            })

        results.append(metrics)
        fitted_models[name] = pipeline

        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

        labels = list(pipeline.classes_)

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=labels,
            xticks_rotation="vertical"
        )
        plt.title(f"{name} Confusion Matrix")
        save_figure(
            f"{name.lower().replace(' ', '_')}_{target}_confusion_matrix.png"
        )

    comparison = pd.DataFrame(results)
    comparison.to_csv(
        OUTPUT_DIR / f"{target}_model_comparison.csv",
        index=False
    )

    print("\nModel comparison:")
    print(comparison.to_string(index=False))

    if target == BINARY_TARGET:
        ranking = choose(
            "Select model ranking metric",
            ["Attack Recall", "F1", "ROC-AUC", "PR-AUC", "Accuracy"],
            "Attack Recall"
        )
    else:
        ranking = choose(
            "Select model ranking metric",
            ["F1 Macro", "Recall Macro", "Precision Macro", "Accuracy"],
            "F1 Macro"
        )

    best_name = comparison.sort_values(
        ranking,
        ascending=False
    ).iloc[0]["Model"]

    model_filename = (
        "best_binary_intrusion_model.joblib"
        if target == BINARY_TARGET
        else "best_multiclass_attack_model.joblib"
    )

    joblib.dump(
        fitted_models[best_name],
        OUTPUT_DIR / model_filename
    )

    print(f"\nBest model by {ranking}: {best_name}")
    print(f"Model saved: outputs/{model_filename}")


def run_feature_importance(df, train_df=None, test_df=None):
    title("FEATURE IMPORTANCE")

    target_choice = choose(
        "Select prediction target",
        ["Binary Intrusion Detection", "Attack Category Classification"],
        "Binary Intrusion Detection"
    )

    target = (
        BINARY_TARGET
        if target_choice == "Binary Intrusion Detection"
        else MULTICLASS_TARGET
    )

    if target not in df.columns:
        print("The selected target is not available.")
        return

    X_train, X_test, y_train, y_test = get_train_test_data(
        df,
        target,
        train_df,
        test_df
    )

    model_name = choose(
        "Select model",
        ["Logistic Regression", "Random Forest", "Extra Trees"],
        "Random Forest"
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("model", get_models()[model_name])
    ])

    pipeline.fit(X_train, y_train)

    if len(X_test) > 2000:
        sample_indices = X_test.sample(
            n=2000,
            random_state=42
        ).index
        X_sample = X_test.loc[sample_indices]
        y_sample = y_test.loc[sample_indices]
    else:
        X_sample = X_test
        y_sample = y_test

    scoring = "f1" if target == BINARY_TARGET else "f1_macro"

    importance = permutation_importance(
        pipeline,
        X_sample,
        y_sample,
        n_repeats=3,
        random_state=42,
        scoring=scoring,
        n_jobs=1
    )

    result = pd.DataFrame({
        "Feature": X_sample.columns,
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
    title("NETWORK TRAFFIC CLUSTERING")

    excluded = [
        "id", "srcip", "dstip",
        BINARY_TARGET, MULTICLASS_TARGET
    ]

    X = df.drop(columns=excluded, errors="ignore")
    X = X.select_dtypes(include=np.number)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")

    if X.shape[1] < 2:
        print("At least two numerical features are required.")
        return

    X = X.sample(n=min(10000, len(X)), random_state=42)
    X = X.fillna(X.median())

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        for column in X.columns:
            q1, q3 = X[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            X[column] = X[column].clip(
                q1 - 1.5 * iqr,
                q3 + 1.5 * iqr
            )

    scaled = StandardScaler().fit_transform(X)
    n_clusters = ask_int(
        "Number of clusters",
        3,
        2,
        min(10, len(X) - 1)
    )

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled)

    score = silhouette_score(
        scaled,
        labels,
        sample_size=min(5000, len(scaled)),
        random_state=42
    )

    print(f"Silhouette score: {score:.4f}")

    result = X.copy()
    result["Cluster"] = labels
    result.to_csv(
        OUTPUT_DIR / "network_traffic_clusters.csv",
        index=False
    )

    coordinates = PCA(n_components=2).fit_transform(scaled)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=coordinates[:, 0],
        y=coordinates[:, 1],
        hue=labels,
        palette="tab10",
        s=25
    )
    plt.title("Network Traffic Clustering")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    save_figure("network_traffic_clustering.png")

    print("\nCluster sizes:")
    print(pd.Series(labels).value_counts().sort_index())

    print("\nClusters are exploratory and are not attack categories.")


def export_dataset(df):
    title("DATASET EXPORT")

    data = prepare_data(df)

    if CONFIG["outliers"] == "Cap at 1.5 IQR":
        excluded = [
            "id", "srcip", "dstip",
            BINARY_TARGET, MULTICLASS_TARGET
        ]

        numeric_columns = [
            column for column in data.select_dtypes(include=np.number).columns
            if column not in excluded
        ]

        for column in numeric_columns:
            q1, q3 = data[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            data[column] = data[column].clip(
                q1 - 1.5 * iqr,
                q3 + 1.5 * iqr
            )

    filename = input("Filename [unsw_nb15_processed]: ").strip()
    filename = filename or "unsw_nb15_processed"

    file_format = choose(
        "Export format",
        ["CSV", "Compressed CSV"],
        "Compressed CSV"
    )

    if file_format == "CSV":
        path = PROCESSED_DIR / f"{filename}.csv"
        data.to_csv(path, index=False)
    else:
        path = PROCESSED_DIR / f"{filename}.csv.gz"
        data.to_csv(path, index=False, compression="gzip")

    print(f"\nDataset exported: {path}")
    print(f"Rows: {data.shape[0]:,}")
    print(f"Columns: {data.shape[1]}")


def main():
    title("UNSW-NB15 NETWORK INTRUSION DETECTION EXPLORER")

    try:
        df, train_df, test_df = load_dataset()
    except Exception as error:
        print(f"Dataset loading failed: {error}")
        return

    print(f"\nDataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns.")

    if train_df is not None and test_df is not None:
        print(f"Training partition: {len(train_df):,} rows")
        print(f"Testing partition: {len(test_df):,} rows")
    else:
        print("No separate training and testing files were detected.")
        print("Classification will use a stratified random split.")

    while True:
        actions = [
            "Dataset Profiling",
            "Configure Preprocessing",
            "Exploratory Data Analysis",
            "Statistical Analysis",
            "Binary Intrusion Detection",
            "Multi-Class Attack Classification",
            "Feature Importance",
            "Network Traffic Clustering",
            "Export Processed Dataset",
            "Exit"
        ]

        if MULTICLASS_TARGET not in df.columns:
            actions.remove("Multi-Class Attack Classification")

        action = choose(
            "Main Menu",
            actions,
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

            elif action == "Binary Intrusion Detection":
                classification_menu(
                    df,
                    BINARY_TARGET,
                    train_df,
                    test_df
                )

            elif action == "Multi-Class Attack Classification":
                classification_menu(
                    df,
                    MULTICLASS_TARGET,
                    train_df,
                    test_df
                )

            elif action == "Feature Importance":
                run_feature_importance(
                    df,
                    train_df,
                    test_df
                )

            elif action == "Network Traffic Clustering":
                run_clustering(prepare_data(df))

            elif action == "Export Processed Dataset":
                export_dataset(df)

            elif action == "Exit":
                print("\nThank you for using UNSW-NB15 Dataset Explorer.")
                break

        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
