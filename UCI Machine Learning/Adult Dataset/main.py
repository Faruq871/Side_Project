import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42
TARGET = "income"

for directory in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def show_title(title):
    print(f"\n{title}")
    print("-" * len(title))


def load_uci_dataset():
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=2)

        X = dataset.data.features.copy()
        y = dataset.data.targets.copy()

        df = pd.concat([X, y], axis=1)

        path = RAW_DIR / "adult.csv"
        df.to_csv(path, index=False)

        print(f"\nDataset downloaded: {path}")
        print(f"Dataset shape: {df.shape}")

        return df

    except Exception as error:
        print(f"\nUCI download failed: {error}")
        return None


def load_local_dataset():
    files = sorted(
        list(RAW_DIR.glob("*.csv")) +
        list(RAW_DIR.glob("*.xlsx")) +
        list(RAW_DIR.glob("*.xls"))
    )

    if not files:
        print("\nNo local dataset found in data/raw/.")
        return None

    show_title("Available Datasets")

    for index, file in enumerate(files, start=1):
        print(f"{index}. {file.name}")

    try:
        choice = int(input("\nSelect a dataset: "))

        if not 1 <= choice <= len(files):
            raise ValueError("Invalid selection.")

        file_path = files[choice - 1]

        if file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)

        print(f"\nLoaded: {file_path.name}")
        return df

    except Exception as error:
        print(f"\nUnable to load dataset: {error}")
        return None


def load_dataset():
    show_title("Dataset Source")

    print("1. Download from UCI Machine Learning Repository")
    print("2. Load a local CSV or Excel file")

    choice = input("\nSelect an option: ").strip()

    if choice == "1":
        return load_uci_dataset()

    if choice == "2":
        return load_local_dataset()

    print("\nInvalid selection.")
    return None


def inspect_data(df):
    show_title("Dataset Overview")

    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nFirst five observations:")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nUnique values:")
    print(df.nunique().to_string())

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\nNumerical summary:")
    numeric = df.select_dtypes(include=np.number)

    if not numeric.empty:
        print(numeric.describe().T.to_string())

    print("\nCategorical summary:")
    categorical = df.select_dtypes(exclude=np.number)

    if not categorical.empty:
        print(categorical.describe().T.to_string())


def clean_data(df):
    show_title("Data Cleaning")

    cleaned = df.copy()

    cleaned.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in cleaned.columns
    ]

    # Normalize whitespace in text columns.
    categorical = cleaned.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in categorical:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace(
            {"?": pd.NA, "": pd.NA}
        )

    # Remove duplicate records.
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()

    print(f"Removed duplicate rows: {before - len(cleaned)}")

    missing = cleaned.isna().sum()

    print("\nMissing values after cleaning:")
    print(missing[missing > 0].to_string())

    output_path = PROCESSED_DIR / "adult_cleaned.csv"
    cleaned.to_csv(output_path, index=False)

    print(f"\nSaved cleaned dataset: {output_path}")
    print("Missing-value imputation will be handled by model pipelines.")

    return cleaned


def detect_target(df):
    candidates = [
        column for column in df.columns
        if column.lower().strip() in [
            "income", "class", "target", "income_class"
        ]
    ]

    if TARGET in df.columns:
        return TARGET

    if len(candidates) == 1:
        return candidates[0]

    show_title("Target Selection")

    print("Available columns:")

    for index, column in enumerate(df.columns, start=1):
        print(f"{index}. {column}")

    try:
        choice = int(input("\nSelect target column: "))

        if not 1 <= choice <= len(df.columns):
            raise ValueError("Invalid selection.")

        return df.columns[choice - 1]

    except Exception as error:
        print(f"\nInvalid target selection: {error}")
        return None


def run_eda(df, target):
    show_title("Exploratory Data Analysis")

    if target not in df.columns:
        print("Target column not found.")
        return

    # Target distribution.
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.countplot(
        data=df,
        x=target,
        hue=target,
        order=df[target].value_counts().index,
        legend=False,
        ax=ax
    )

    ax.set_title("Income Class Distribution")
    ax.set_xlabel("Income")
    ax.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "income_distribution.png", dpi=300)
    plt.show()
    plt.close(fig)

    # Numerical distributions.
    numeric = df.select_dtypes(include=np.number)

    if not numeric.empty:
        numeric.hist(
            figsize=(14, 10),
            bins=25,
            edgecolor="black"
        )

        plt.suptitle("Numerical Feature Distributions")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "numerical_distributions.png", dpi=300)
        plt.show()
        plt.close("all")

        correlation = numeric.corr()

        fig, ax = plt.subplots(figsize=(10, 7))

        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax
        )

        ax.set_title("Numerical Feature Correlation")

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=300)
        plt.show()
        plt.close(fig)

    # Categorical relationships.
    categorical = [
        column for column in df.select_dtypes(
            exclude=np.number
        ).columns
        if column != target
    ]

    for column in categorical[:5]:
        counts = pd.crosstab(
            df[column],
            df[target],
            normalize="index"
        )

        if len(counts) > 20:
            counts = counts.head(20)

        fig, ax = plt.subplots(figsize=(11, 5))

        counts.plot(
            kind="bar",
            stacked=True,
            ax=ax
        )

        ax.set_title(f"{target} Distribution by {column}")
        ax.set_ylabel("Proportion")
        ax.set_xlabel(column)
        ax.legend(title=target)

        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"{column}_income_distribution.png",
            dpi=300
        )
        plt.show()
        plt.close(fig)

    print(f"\nEDA results saved in: {OUTPUT_DIR}")


def build_preprocessor(X):
    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_columns:
        transformers.append((
            "numeric",
            numeric_pipeline,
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
        remainder="drop"
    )


def normalize_target(y):
    return y.astype("string").str.strip().str.rstrip(".")


def train_model(df, target):
    show_title("Classification Modeling")

    if target not in df.columns:
        print("Target column not found.")
        return

    data = df.copy()

    data[target] = normalize_target(data[target])
    data = data.dropna(subset=[target])

    X = data.drop(columns=[target])
    y = data[target]

    if X.empty or y.nunique() < 2:
        print("Insufficient features or target classes.")
        return

    if y.value_counts().min() < 2:
        print("Each target class must contain at least two observations.")
        return

    print("\nTarget distribution:")
    print(y.value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    models = {
        "1": (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight=None
            )
        ),
        "2": (
            "Decision Tree",
            DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                class_weight=None
            )
        ),
        "3": (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight=None
            )
        ),
        "4": (
            "Extra Trees",
            ExtraTreesClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight=None
            )
        )
    }

    show_title("Available Algorithms")

    for key, (name, _) in models.items():
        print(f"{key}. {name}")

    print("5. Compare all algorithms")

    choice = input("\nSelect an algorithm: ").strip()

    if choice not in ["1", "2", "3", "4", "5"]:
        print("Invalid selection.")
        return

    show_title("Class Weight")

    print("1. None")
    print("2. Balanced")

    weight_choice = input("\nSelect class weighting: ").strip()

    if weight_choice not in ["1", "2"]:
        print("Invalid selection.")
        return

    class_weight = "balanced" if weight_choice == "2" else None

    selected_models = (
        list(models.items())
        if choice == "5"
        else [(choice, models[choice])]
    )

    results = []
    trained_models = {}

    for key, (name, estimator) in selected_models:
        print(f"\nTraining {name}...")

        if hasattr(estimator, "class_weight"):
            estimator.set_params(class_weight=class_weight)

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator)
        ])

        try:
            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
            recall = recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
            f1 = f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )

            auc = np.nan

            if len(np.unique(y_test)) == 2:
                positive_class = pipeline.classes_[1]

                probabilities = pipeline.predict_proba(X_test)[:, 1]

                auc = roc_auc_score(
                    (y_test == positive_class).astype(int),
                    probabilities
                )

            results.append({
                "Model": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "ROC_AUC": auc
            })

            trained_models[name] = pipeline

            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-score: {f1:.4f}")

            if not np.isnan(auc):
                print(f"ROC-AUC: {auc:.4f}")

            print("\nClassification Report:")
            print(classification_report(
                y_test,
                predictions,
                zero_division=0
            ))

            # Save confusion matrix.
            fig, ax = plt.subplots(figsize=(7, 6))

            ConfusionMatrixDisplay.from_predictions(
                y_test,
                predictions,
                ax=ax,
                xticks_rotation=45
            )

            ax.set_title(f"{name} - Confusion Matrix")
            plt.tight_layout()

            plt.savefig(
                OUTPUT_DIR / f"confusion_matrix_{key}.png",
                dpi=300
            )

            plt.show()
            plt.close(fig)

            # Save ROC curve for binary classification.
            if not np.isnan(auc):
                fig, ax = plt.subplots(figsize=(7, 6))

                RocCurveDisplay.from_predictions(
                    (y_test == positive_class).astype(int),
                    probabilities,
                    ax=ax
                )

                ax.set_title(f"{name} - ROC Curve")

                plt.tight_layout()
                plt.savefig(
                    OUTPUT_DIR / f"roc_curve_{key}.png",
                    dpi=300
                )

                plt.show()
                plt.close(fig)

            # Save predictions.
            prediction_output = pd.DataFrame({
                "Actual": y_test.to_numpy(),
                "Predicted": predictions
            })

            prediction_output.to_csv(
                OUTPUT_DIR / f"predictions_{key}.csv",
                index=False
            )

            # Stratified cross-validation.
            min_class_count = y_train.value_counts().min()
            cv_splits = min(5, int(min_class_count))

            if cv_splits >= 2:
                cv = StratifiedKFold(
                    n_splits=cv_splits,
                    shuffle=True,
                    random_state=RANDOM_STATE
                )

                scores = cross_validate(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=["accuracy", "f1_weighted"],
                    n_jobs=-1
                )

                print(
                    f"Cross-validation accuracy: "
                    f"{scores['test_accuracy'].mean():.4f}"
                )

                print(
                    f"Cross-validation F1: "
                    f"{scores['test_f1_weighted'].mean():.4f}"
                )

        except Exception as error:
            print(f"Training failed: {error}")

    if not results:
        print("\nNo models were successfully trained.")
        return

    results_df = pd.DataFrame(results).sort_values(
        "F1",
        ascending=False
    )

    show_title("Model Comparison")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    model_path = OUTPUT_DIR / "best_model.joblib"

    joblib.dump(best_model, model_path)

    print(f"\nBest model by weighted F1-score: {best_name}")
    print(f"Saved model: {model_path}")


def export_dataset(df):
    output_path = PROCESSED_DIR / "adult_processed.csv"

    df.to_csv(output_path, index=False)

    print(f"\nDataset exported to: {output_path}")


def main():
    show_title("Adult Income Classification Project")

    df = load_dataset()

    if df is None:
        print("\nNo dataset loaded. Exiting.")
        return

    target = detect_target(df)

    if target is None:
        print("\nUnable to determine target column.")
        return

    while True:
        show_title("Main Menu")

        print("1. Inspect dataset")
        print("2. Clean dataset")
        print("3. Exploratory data analysis")
        print("4. Train classification models")
        print("5. Export processed dataset")
        print("6. Reload dataset")
        print("7. Change target column")
        print("0. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            inspect_data(df)

        elif choice == "2":
            df = clean_data(df)

        elif choice == "3":
            run_eda(df, target)

        elif choice == "4":
            train_model(df, target)

        elif choice == "5":
            export_dataset(df)

        elif choice == "6":
            new_df = load_dataset()

            if new_df is not None:
                df = new_df
                target = detect_target(df)

        elif choice == "7":
            new_target = detect_target(df)

            if new_target is not None:
                target = new_target

        elif choice == "0":
            print("\nProgram terminated.")
            break

        else:
            print("\nInvalid selection. Please try again.")


if __name__ == "__main__":
    main()
