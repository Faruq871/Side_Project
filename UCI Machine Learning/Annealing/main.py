
from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ucimlrepo import fetch_ucirepo

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for directory in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATASET_ID = 3
RANDOM_STATE = 42
TARGET_COLUMN = "class"

df = None
target_column = TARGET_COLUMN
uci_variables = None
uci_metadata = None
best_pipeline = None


def print_line():
    print("-" * 65)


def pause():
    input("\nPress Enter to continue...")


def load_from_uci():
    global uci_variables, uci_metadata

    try:
        print("\nFetching Annealing dataset from UCI...")
        dataset = fetch_ucirepo(id=DATASET_ID)

        X = dataset.data.features
        y = dataset.data.targets

        if X is None or y is None:
            raise ValueError("UCI did not return both features and targets.")

        if X.empty or y.empty:
            raise ValueError("The returned features or targets are empty.")

        data = pd.concat([X, y], axis=1)

        if data.columns.duplicated().any():
            raise ValueError("Duplicate column names were returned by UCI.")

        uci_variables = dataset.variables.copy()
        uci_metadata = dataset.metadata

        data.to_csv(RAW_DIR / "annealing.csv", index=False)
        uci_variables.to_csv(
            RAW_DIR / "annealing_variables.csv",
            index=False,
        )

        print("\nDataset successfully retrieved.")
        print(f"Dataset name: {getattr(uci_metadata, 'name', 'Annealing')}")
        print(f"UCI ID: {getattr(uci_metadata, 'uci_id', DATASET_ID)}")
        print(f"Rows: {data.shape[0]}")
        print(f"Columns: {data.shape[1]}")
        print(f"Feature columns: {list(X.columns)}")
        print(f"Target columns: {list(y.columns)}")

        print(f"\nRaw data saved to: {RAW_DIR / 'annealing.csv'}")
        print(
            "Variable metadata saved to: "
            f"{RAW_DIR / 'annealing_variables.csv'}"
        )

        return data

    except Exception as error:
        print(f"\nUnable to fetch the UCI dataset: {error}")
        return None


def load_from_file():
    files = (
        list(RAW_DIR.glob("*.csv"))
        + list(RAW_DIR.glob("*.xlsx"))
        + list(RAW_DIR.glob("*.xls"))
    )

    if not files:
        print("No CSV or Excel files found in data/raw/.")
        return None

    print("\nAvailable files:")
    for index, file in enumerate(files, start=1):
        print(f"{index}. {file.name}")

    try:
        choice = int(input("Select a file: ")) - 1

        if choice < 0 or choice >= len(files):
            raise ValueError("Invalid file selection.")

        file = files[choice]

        if file.suffix.lower() == ".csv":
            return pd.read_csv(file)

        return pd.read_excel(file)

    except (ValueError, OSError, ImportError) as error:
        print(f"Unable to load file: {error}")
        return None


def detect_target(data):
    normalized = {
        str(column).strip().lower(): column
        for column in data.columns
    }

    for candidate in ("class", "target", "label"):
        if candidate in normalized:
            return normalized[candidate]

    print("\nTarget column was not detected automatically.")
    print("Available columns:", list(data.columns))

    selected = input("Enter the target column name: ").strip()

    if selected not in data.columns:
        print("The selected target column does not exist.")
        return None

    return selected


def load_dataset():
    global df, target_column, best_pipeline

    print("\nDataset source")
    print("1. UCI Machine Learning Repository")
    print("2. Local CSV or Excel file")

    choice = input("Select an option: ").strip()

    if choice == "1":
        data = load_from_uci()
    elif choice == "2":
        data = load_from_file()
    else:
        print("Invalid option.")
        return

    if data is None or data.empty:
        print("Dataset was not loaded.")
        return

    df = data.copy()
    target_column = detect_target(df)
    best_pipeline = None

    if target_column is None:
        print("Dataset loaded, but no valid target was selected.")
        return

    print(f"\nLoaded {df.shape[0]} rows and {df.shape[1]} columns.")
    print(f"Target column: {target_column}")


def inspect_data():
    if df is None:
        print("Load a dataset first.")
        return

    print_line()
    print("DATASET OVERVIEW")
    print_line()

    print(f"Shape: {df.shape}")
    print(f"Target: {target_column}")

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    print(
        missing.sort_values(ascending=False).to_string()
        if not missing.empty
        else "No missing values detected."
    )

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\nUnique values per column:")
    print(df.nunique(dropna=False).to_string())

    print("\nNumerical summary:")
    numerical = df.select_dtypes(include=np.number)

    if not numerical.empty:
        print(numerical.describe().to_string())
    else:
        print("No numerical columns detected.")

    print("\nCategorical summary:")
    categorical = df.select_dtypes(exclude=np.number)

    if not categorical.empty:
        print(categorical.describe().to_string())
    else:
        print("No categorical columns detected.")

    if uci_variables is not None:
        print("\nUCI variable definitions:")
        print(uci_variables.to_string(index=False))


def clean_data():
    global df, best_pipeline

    if df is None:
        print("Load a dataset first.")
        return

    data = df.copy()
    data.columns = [str(column).strip() for column in data.columns]

    # Trim text values and normalize explicit missing-value markers.
    # The '-' category is intentionally preserved.
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

        data[column] = data[column].replace({
            "": np.nan,
            "?": np.nan,
        })

    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate rows removed: {before - len(data)}")

    if target_column not in data.columns:
        print("Target column is not present.")
        return

    before = len(data)
    data = data.dropna(subset=[target_column]).reset_index(drop=True)
    print(f"Rows with missing target removed: {before - len(data)}")

    df = data
    best_pipeline = None

    output_path = PROCESSED_DIR / "annealing_cleaned.csv"
    df.to_csv(output_path, index=False)

    print(f"\nCleaned dataset saved to: {output_path}")
    print(f"Final shape: {df.shape}")


def run_eda():
    if df is None:
        print("Load a dataset first.")
        return

    if target_column not in df.columns:
        print("Target column not found.")
        return

    data = df.copy()

    # Target distribution
    target_counts = data[target_column].astype(str).value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        x=target_counts.index,
        y=target_counts.values,
        ax=ax,
    )
    ax.set_title("Annealing Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=300)
    plt.show()
    plt.close()

    target_counts.rename("count").to_csv(
        OUTPUT_DIR / "class_distribution.csv"
    )

    # Numerical feature distributions
    numerical_columns = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    if numerical_columns:
        data[numerical_columns].hist(
            figsize=(14, 10),
            bins=20,
        )
        plt.suptitle("Numerical Feature Distributions")
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / "numerical_distributions.png",
            dpi=300,
        )
        plt.show()
        plt.close()

        correlation = data[numerical_columns].corr()

        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(
            correlation,
            cmap="coolwarm",
            center=0,
            ax=ax,
        )
        ax.set_title("Numerical Feature Correlation")
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / "correlation_matrix.png",
            dpi=300,
        )
        plt.show()
        plt.close()

    # Categorical feature distributions
    categorical_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    categorical_columns = [
        column for column in categorical_columns
        if column != target_column
    ]

    for column in categorical_columns[:8]:
        counts = (
            data[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(
            x=counts.values,
            y=counts.index,
            ax=ax,
        )
        ax.set_title(f"Category Distribution: {column}")
        ax.set_xlabel("Number of Samples")
        ax.set_ylabel(column)
        plt.tight_layout()

        safe_name = "".join(
            char if char.isalnum() else "_"
            for char in str(column)
        )

        plt.savefig(
            OUTPUT_DIR / f"category_{safe_name}.png",
            dpi=300,
        )
        plt.show()
        plt.close()

    proportions = (
        data[target_column]
        .astype(str)
        .value_counts(normalize=True)
        .mul(100)
        .rename("percentage")
    )

    proportions.to_csv(OUTPUT_DIR / "class_proportions.csv")

    print("\nClass proportions (%):")
    print(proportions.round(2).to_string())

    print(f"\nEDA outputs saved to: {OUTPUT_DIR}")


def build_preprocessor(X):
    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical_columns,
        ))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ))

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def get_models():
    return {
        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent",
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_models():
    global best_pipeline

    if df is None:
        print("Load a dataset first.")
        return

    if target_column not in df.columns:
        print("Target column not found.")
        return

    data = df.dropna(subset=[target_column]).copy()

    X = data.drop(columns=[target_column])
    y = data[target_column].astype(str).str.strip()

    if X.empty:
        print("No feature columns available.")
        return

    if y.nunique() < 2:
        print("Classification requires at least two target classes.")
        return

    class_counts = y.value_counts()

    print("\nTarget class distribution:")
    print(class_counts.to_string())

    if class_counts.min() < 2:
        print(
            "At least one class has fewer than two samples. "
            "Stratified splitting is not reliable."
        )
        return

    n_classes = y.nunique()
    test_size = max(0.2, n_classes / len(y))
    test_size = min(test_size, 0.4)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    results = []
    fitted_models = {}

    print("\nTraining classification models...")

    for name, model in get_models().items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", model),
        ])

        try:
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            metrics = {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "balanced_accuracy": balanced_accuracy_score(
                    y_test, predictions
                ),
                "macro_precision": precision_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                ),
                "macro_recall": recall_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                ),
                "macro_f1": f1_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                ),
            }

            results.append(metrics)
            fitted_models[name] = pipeline

            print(f"\n{name}")
            for metric, value in metrics.items():
                if metric != "model":
                    print(f"{metric}: {value:.4f}")

        except Exception as error:
            print(f"\n{name} failed: {error}")

    if not results:
        print("No model was trained successfully.")
        return

    results_df = pd.DataFrame(results).sort_values(
        "macro_f1",
        ascending=False,
    )

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    best_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_models[best_name]

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model by macro F1: {best_name}")

    predictions = best_pipeline.predict(X_test)

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0,
    ))

    # Confusion matrix
    labels = sorted(y.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix: {best_name}")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300,
    )
    plt.show()
    plt.close()

    # Cross-validation uses only the training partition.
    minimum_class_count = int(y_train.value_counts().min())
    folds = min(5, minimum_class_count)

    if folds >= 2:
        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        cv_pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", get_models()[best_name]),
        ])

        scores = cross_validate(
            cv_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
                "macro_f1": "f1_macro",
            },
            n_jobs=1,
            error_score="raise",
        )

        cv_rows = []

        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            values = scores[f"test_{metric}"]

            cv_rows.append({
                "metric": metric,
                "mean": values.mean(),
                "std": values.std(),
            })

        cv_results = pd.DataFrame(cv_rows)
        cv_results.to_csv(
            OUTPUT_DIR / "cross_validation.csv",
            index=False,
        )

        print("\nCross-validation results:")
        print(cv_results.to_string(index=False))
    else:
        print("\nCross-validation skipped: insufficient class samples.")

    # Save fitted pipeline and test predictions.
    joblib.dump(
        best_pipeline,
        OUTPUT_DIR / "best_model.joblib",
    )

    pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted": predictions,
    }).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    print("\nTraining completed.")
    print(f"Selected model: {best_name}")
    print(f"Model saved to: {OUTPUT_DIR / 'best_model.joblib'}")


def export_dataset():
    if df is None:
        print("Load a dataset first.")
        return

    output_path = PROCESSED_DIR / "annealing_export.csv"
    df.to_csv(output_path, index=False)

    print(f"Dataset exported to: {output_path}")


def show_menu():
    print("\nANNEALING DATASET PROJECT")
    print_line()
    print("1. Load dataset")
    print("2. Inspect dataset")
    print("3. Clean dataset")
    print("4. Exploratory data analysis")
    print("5. Train and evaluate models")
    print("6. Export current dataset")
    print("7. Exit")
    print_line()


def main():
    while True:
        show_menu()
        choice = input("Select an option: ").strip()

        if choice == "1":
            load_dataset()
        elif choice == "2":
            inspect_data()
        elif choice == "3":
            clean_data()
        elif choice == "4":
            run_eda()
        elif choice == "5":
            train_models()
        elif choice == "6":
            export_dataset()
        elif choice == "7":
            print("Exiting Annealing project.")
            break
        else:
            print("Invalid option.")

        pause()


if __name__ == "__main__":
    main()
