
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for directory in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "Rings"

sns.set_theme(style="whitegrid")


def show_title(title):
    print(f"\n{title}")
    print("-" * len(title))


def load_uci_dataset():
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=1)

        features = dataset.data.features.copy()
        target = dataset.data.targets.copy()

        df = pd.concat([features, target], axis=1)

        file_path = RAW_DIR / "abalone.csv"
        df.to_csv(file_path, index=False)

        print(f"\nDataset downloaded successfully: {file_path}")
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

        if file_path.suffix == ".csv":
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

    print(f"Shape: {df.shape}")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\nNumerical summary:")
    print(df.describe().T.to_string())

    print("\nCategorical summary:")
    categorical = df.select_dtypes(include=["object", "category"])

    if not categorical.empty:
        print(categorical.describe().T.to_string())
    else:
        print("No categorical columns found.")


def clean_data(df):
    show_title("Data Cleaning")

    cleaned = df.copy()

    original_rows = len(cleaned)

    cleaned.columns = [
        str(column).strip().replace(" ", "_")
        for column in cleaned.columns
    ]

    cleaned = cleaned.drop_duplicates()

    numeric_columns = cleaned.select_dtypes(
        include=np.number
    ).columns

    categorical_columns = cleaned.select_dtypes(
        exclude=np.number
    ).columns

    for column in numeric_columns:
        cleaned[column] = cleaned[column].replace(
            [np.inf, -np.inf], np.nan
        )
        cleaned[column] = cleaned[column].fillna(
            cleaned[column].median()
        )

    for column in categorical_columns:
        mode = cleaned[column].mode()

        if not mode.empty:
            cleaned[column] = cleaned[column].fillna(mode.iloc[0])

    output_path = PROCESSED_DIR / "abalone_cleaned.csv"
    cleaned.to_csv(output_path, index=False)

    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(cleaned)}")
    print(f"Removed duplicates: {original_rows - len(cleaned)}")
    print(f"Remaining missing values: {cleaned.isnull().sum().sum()}")
    print(f"Saved to: {output_path}")

    return cleaned


def run_eda(df):
    show_title("Exploratory Data Analysis")

    if TARGET not in df.columns:
        print(f"Target column '{TARGET}' not found.")
        return

    numerical = df.select_dtypes(include=np.number)

    if numerical.empty:
        print("No numerical columns available.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        data=df,
        x=TARGET,
        bins=25,
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title("Distribution of Abalone Rings")

    sns.boxplot(
        data=df,
        x=TARGET,
        ax=axes[1]
    )

    axes[1].set_title("Abalone Rings Boxplot")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=300)
    plt.show()
    plt.close()

    correlation = numerical.corr()

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=300)
    plt.show()
    plt.close()

    features = [
        column for column in numerical.columns
        if column != TARGET
    ]

    if features:
        selected = features[:6]

        plot_data = df[selected + [TARGET]].melt(
            id_vars=TARGET,
            var_name="Feature",
            value_name="Value"
        )

        grid = sns.lmplot(
            data=plot_data,
            x="Value",
            y=TARGET,
            col="Feature",
            col_wrap=3,
            height=3.5,
            scatter_kws={"alpha": 0.35, "s": 12},
            line_kws={"color": "red"}
        )

        grid.fig.suptitle(
            "Feature Relationships with Rings",
            y=1.03
        )

        grid.savefig(
            OUTPUT_DIR / "feature_relationships.png",
            dpi=300
        )

        plt.show()
        plt.close("all")

    print(f"\nEDA results saved in: {OUTPUT_DIR}")


def build_preprocessor(X):
    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numerical_columns:
        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical_columns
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


def train_model(df):
    show_title("Regression Modeling")

    if TARGET not in df.columns:
        print(f"Target column '{TARGET}' not found.")
        return

    data = df.copy()

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce"
    )

    data = data.dropna(subset=[TARGET])

    if data.empty:
        print("No valid target observations.")
        return

    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    if X.empty or len(data) < 5:
        print("Insufficient data for model training.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    models = {
        "1": ("Linear Regression", LinearRegression()),
        "2": ("Ridge Regression", Ridge(alpha=1.0)),
        "3": (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        ),
        "4": (
            "Extra Trees",
            ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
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

    selected_models = (
        list(models.items())
        if choice == "5"
        else [(choice, models[choice])]
    )

    results = []
    trained_models = {}

    for key, (name, estimator) in selected_models:
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator)
        ])

        try:
            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)

            results.append({
                "Model": name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            })

            trained_models[name] = pipeline

            prediction_output = pd.DataFrame({
                "Actual_Rings": y_test.to_numpy(),
                "Predicted_Rings": predictions,
                "Predicted_Age": predictions + 1.5
            })

            prediction_output.to_csv(
                OUTPUT_DIR / f"predictions_{key}.csv",
                index=False
            )

            print(f"MAE: {mae:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"R2: {r2:.4f}")

            if len(X_train) >= 10:
                cv = cross_validate(
                    pipeline,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="neg_mean_absolute_error",
                    n_jobs=-1
                )

                print(
                    "5-Fold CV MAE: "
                    f"{-cv['test_score'].mean():.4f}"
                )

        except Exception as error:
            print(f"Training failed: {error}")

    if not results:
        print("\nNo models were successfully trained.")
        return

    results_df = pd.DataFrame(results).sort_values("RMSE")

    show_title("Model Comparison")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    joblib.dump(
        best_model,
        OUTPUT_DIR / "best_model.joblib"
    )

    print(f"\nBest model based on test RMSE: {best_name}")
    print(f"Saved model: {OUTPUT_DIR / 'best_model.joblib'}")


def export_dataset(df):
    output_path = PROCESSED_DIR / "abalone_processed.csv"

    df.to_csv(output_path, index=False)

    print(f"\nDataset exported to: {output_path}")


def main():
    show_title("Abalone Machine Learning Project")

    df = load_dataset()

    if df is None:
        print("\nNo dataset loaded. Exiting.")
        return

    while True:
        show_title("Main Menu")

        print("1. Inspect dataset")
        print("2. Clean dataset")
        print("3. Exploratory data analysis")
        print("4. Train regression models")
        print("5. Export processed dataset")
        print("6. Reload dataset")
        print("0. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            inspect_data(df)

        elif choice == "2":
            df = clean_data(df)

        elif choice == "3":
            run_eda(df)

        elif choice == "4":
            train_model(df)

        elif choice == "5":
            export_dataset(df)

        elif choice == "6":
            new_df = load_dataset()

            if new_df is not None:
                df = new_df

        elif choice == "0":
            print("\nProgram terminated.")
            break

        else:
            print("\nInvalid selection. Please try again.")


if __name__ == "__main__":
    main()
