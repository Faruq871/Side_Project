
from pathlib import Path
import re
import warnings

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

DATASET_ID = "vjchoudhary7/customer-segmentation-tutorial-in-python"
RANDOM_STATE = 42

for folder in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def title(text):
    print(f"\n{text}\n")


def pause():
    input("\nPress Enter to continue...")


def choose(options, prompt="Select an option: "):
    for number, option in enumerate(options, 1):
        print(f"{number}. {option}")

    while True:
        value = input(prompt).strip()
        if value.isdigit() and 1 <= int(value) <= len(options):
            return int(value)
        print("Invalid selection. Please try again.")


def ask_number(prompt, default, minimum=None, maximum=None):
    while True:
        value = input(f"{prompt} [{default}]: ").strip()

        try:
            number = float(value) if value else float(default)

            if minimum is not None and number < minimum:
                print(f"Value must be at least {minimum}.")
                continue

            if maximum is not None and number > maximum:
                print(f"Value must not exceed {maximum}.")
                continue

            return number

        except ValueError:
            print("Please enter a valid number.")


def find_data_files(folder):
    extensions = {".csv", ".xlsx", ".xls"}
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def download_dataset():
    title("Dataset Download")

    try:
        download_path = Path(kagglehub.dataset_download(DATASET_ID))
        files = find_data_files(download_path)

        if not files:
            print("No CSV or Excel dataset was found.")
            return None

        print(f"Downloaded dataset to: {download_path}")
        return files

    except Exception as error:
        print(f"Dataset download failed: {error}")
        print("Check your internet connection and Kaggle authentication.")
        return None


def select_dataset():
    title("Dataset Selection")

    local_files = find_data_files(RAW_DIR)

    if local_files:
        print("Local dataset files were found:")

        for index, file in enumerate(local_files, 1):
            print(f"{index}. {file.name}")

        print(f"{len(local_files) + 1}. Download from Kaggle")

        selection = choose(
            [file.name for file in local_files] + ["Download from Kaggle"]
        )

        if selection <= len(local_files):
            return local_files[selection - 1]

    downloaded_files = download_dataset()

    if not downloaded_files:
        return None

    if len(downloaded_files) == 1:
        return downloaded_files[0]

    print("\nAvailable downloaded files:")

    for index, file in enumerate(downloaded_files, 1):
        print(f"{index}. {file.name}")

    selection = choose([file.name for file in downloaded_files])
    return downloaded_files[selection - 1]


def read_dataset(file_path):
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        for encoding in ["utf-8", "ISO-8859-1", "cp1252"]:
            try:
                return pd.read_csv(file_path, encoding=encoding)
            except UnicodeDecodeError:
                continue

        raise ValueError("Unable to decode the CSV file.")

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError(f"Unsupported file format: {suffix}")


def normalize_columns(df):
    aliases = {
        "customerid": "customer_id",
        "gender": "gender",
        "age": "age",
        "annualincomek": "annual_income",
        "annualincome": "annual_income",
        "spendingscore1100": "spending_score",
        "spendingscore": "spending_score",
    }

    normalized = {}

    for column in df.columns:
        key = re.sub(r"[^a-z0-9]", "", str(column).lower())
        normalized[column] = aliases.get(key, key)

    df = df.rename(columns=normalized)

    required = {
        "customer_id",
        "gender",
        "age",
        "annual_income",
        "spending_score",
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    return df[list(required)]


def load_data():
    file_path = select_dataset()

    if file_path is None:
        return None

    try:
        df = normalize_columns(read_dataset(file_path))

        for column in ["age", "annual_income", "spending_score"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        df["customer_id"] = df["customer_id"].astype("string")
        df["gender"] = df["gender"].astype("string").str.strip().str.title()

        df = df.drop_duplicates()
        df = df.dropna(
            subset=[
                "customer_id",
                "gender",
                "age",
                "annual_income",
                "spending_score",
            ]
        ).copy()

        print(f"\nLoaded: {file_path.name}")
        print(f"Valid customer records: {len(df):,}")

        return df

    except Exception as error:
        print(f"Could not load the dataset: {error}")
        return None


def inspect_data(df):
    title("Dataset Inspection")

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    print("\nColumn information:")
    df.info()

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nNumerical summary:")
    print(
        df[["age", "annual_income", "spending_score"]]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nGender distribution:")
    print(df["gender"].value_counts().to_string())

    print("\nFirst five records:")
    print(df.head().to_string(index=False))


def data_visualization(df):
    title("Exploratory Data Analysis")

    numerical = ["age", "annual_income", "spending_score"]

    for column in numerical:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[column], kde=True, bins=20)
        plt.title(f"Distribution of {column.replace('_', ' ').title()}")
        plt.xlabel(column.replace("_", " ").title())
        plt.ylabel("Number of Customers")
        save_figure(f"{column}_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="gender")
    plt.title("Customer Distribution by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Number of Customers")
    save_figure("gender_distribution.png")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="annual_income",
        y="spending_score",
        hue="gender",
        s=70,
    )
    plt.title("Annual Income vs Spending Score")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    save_figure("income_vs_spending.png")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="age",
        y="spending_score",
        hue="gender",
        s=70,
    )
    plt.title("Age vs Spending Score")
    plt.xlabel("Age")
    plt.ylabel("Spending Score")
    save_figure("age_vs_spending.png")

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        df[numerical].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
    )
    plt.title("Numerical Feature Correlation")
    save_figure("correlation_matrix.png")


def save_figure(filename):
    path = FIGURE_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {path}")


def select_features(df):
    title("Feature Selection")

    options = [
        "Annual Income and Spending Score",
        "Age, Annual Income, and Spending Score",
        "Age, Annual Income, Spending Score, and Gender",
    ]

    selection = choose(options)

    if selection == 1:
        numeric_features = ["annual_income", "spending_score"]
        use_gender = False

    elif selection == 2:
        numeric_features = ["age", "annual_income", "spending_score"]
        use_gender = False

    else:
        numeric_features = ["age", "annual_income", "spending_score"]
        use_gender = True

    features = df[numeric_features].copy()

    if use_gender:
        gender_encoded = pd.get_dummies(
            df["gender"],
            prefix="gender",
            dtype=int,
        )
        features = pd.concat([features, gender_encoded], axis=1)

    return features, numeric_features, use_gender


def prepare_features(features):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    scaled_df = pd.DataFrame(
        scaled,
        columns=features.columns,
        index=features.index,
    )

    return scaled_df, scaler


def evaluate_clusters(data, labels):
    labels = np.asarray(labels)
    valid_mask = labels != -1
    valid_labels = labels[valid_mask]
    cluster_count = len(np.unique(valid_labels))

    if cluster_count < 2 or cluster_count >= len(valid_labels):
        return np.nan

    return silhouette_score(data[valid_mask], valid_labels)


def compare_kmeans(scaled_features):
    title("K-Means Cluster Evaluation")

    maximum = min(10, len(scaled_features) - 1)

    if maximum < 2:
        print("Not enough records for cluster evaluation.")
        return

    results = []

    for k in range(2, maximum + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
        )

        labels = model.fit_predict(scaled_features)

        results.append({
            "clusters": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(scaled_features, labels),
        })

    results_df = pd.DataFrame(results)

    print(results_df.round(4).to_string(index=False))
    results_df.to_csv(OUTPUT_DIR / "kmeans_evaluation.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(
        results_df["clusters"],
        results_df["inertia"],
        marker="o",
    )
    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    save_figure("elbow_method.png")

    plt.figure(figsize=(8, 5))
    plt.plot(
        results_df["clusters"],
        results_df["silhouette"],
        marker="o",
    )
    plt.title("Silhouette Score by Number of Clusters")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    save_figure("silhouette_scores.png")

    best = results_df.loc[results_df["silhouette"].idxmax()]
    print(
        f"\nHighest silhouette score: "
        f"k={int(best['clusters'])}, "
        f"score={best['silhouette']:.4f}"
    )


def plot_clusters(scaled_features, labels, filename):
    labels = np.asarray(labels)

    if scaled_features.shape[1] == 2:
        coordinates = scaled_features.to_numpy()
        axis_labels = list(scaled_features.columns)

    else:
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        coordinates = pca.fit_transform(scaled_features)
        axis_labels = ["Principal Component 1", "Principal Component 2"]

        print(
            "PCA explained variance: "
            f"{pca.explained_variance_ratio_.sum():.2%}"
        )

    plot_data = pd.DataFrame({
        "x": coordinates[:, 0],
        "y": coordinates[:, 1],
        "cluster": labels.astype(str),
    })

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=plot_data,
        x="x",
        y="y",
        hue="cluster",
        palette="tab10",
        s=75,
    )

    plt.title("Customer Clusters")
    plt.xlabel(axis_labels[0])
    plt.ylabel(axis_labels[1])
    save_figure(filename)


def cluster_profile(df, labels):
    result = df.copy()
    result["cluster"] = labels

    numeric_profile = result.groupby("cluster").agg(
        customer_count=("customer_id", "count"),
        average_age=("age", "mean"),
        average_income=("annual_income", "mean"),
        average_spending_score=("spending_score", "mean"),
    )

    gender_profile = pd.crosstab(
        result["cluster"],
        result["gender"],
        normalize="index",
    ) * 100

    print("\nCluster profile:")
    print(numeric_profile.round(2).to_string())

    print("\nGender distribution within clusters (%):")
    print(gender_profile.round(2).to_string())

    numeric_profile.to_csv(OUTPUT_DIR / "cluster_profile.csv")
    gender_profile.to_csv(OUTPUT_DIR / "cluster_gender_profile.csv")

    return result


def run_kmeans(df, scaled_features):
    title("K-Means Clustering")

    k = int(ask_number(
        "Number of clusters",
        5,
        minimum=2,
        maximum=len(df) - 1,
    ))

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10,
    )

    labels = model.fit_predict(scaled_features)
    score = silhouette_score(scaled_features, labels)

    print(f"\nNumber of clusters: {k}")
    print(f"Inertia: {model.inertia_:.4f}")
    print(f"Silhouette score: {score:.4f}")

    plot_clusters(scaled_features, labels, "kmeans_clusters.png")
    result = cluster_profile(df, labels)

    result.to_csv(
        PROCESSED_DIR / "kmeans_customer_segments.csv",
        index=False,
    )

    return result, model


def run_agglomerative(df, scaled_features):
    title("Agglomerative Clustering")

    k = int(ask_number(
        "Number of clusters",
        5,
        minimum=2,
        maximum=len(df) - 1,
    ))

    linkage = choose(
        ["ward", "complete", "average"],
        "Select linkage method: ",
    )

    linkage_method = ["ward", "complete", "average"][linkage - 1]

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage=linkage_method,
    )

    labels = model.fit_predict(scaled_features)
    score = silhouette_score(scaled_features, labels)

    print(f"\nNumber of clusters: {k}")
    print(f"Linkage: {linkage_method}")
    print(f"Silhouette score: {score:.4f}")

    plot_clusters(
        scaled_features,
        labels,
        "agglomerative_clusters.png",
    )

    result = cluster_profile(df, labels)

    result.to_csv(
        PROCESSED_DIR / "agglomerative_customer_segments.csv",
        index=False,
    )

    return result, model


def run_dbscan(df, scaled_features):
    title("DBSCAN Clustering")

    eps = ask_number(
        "Epsilon",
        0.5,
        minimum=0.01,
    )

    min_samples = int(ask_number(
        "Minimum samples",
        5,
        minimum=2,
        maximum=len(df),
    ))

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
    )

    labels = model.fit_predict(scaled_features)
    cluster_count = len(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))
    score = evaluate_clusters(scaled_features, labels)

    print(f"\nClusters found: {cluster_count}")
    print(f"Noise records: {noise_count}")
    print(
        f"Silhouette score: {score:.4f}"
        if not np.isnan(score)
        else "Silhouette score: Not defined for this clustering result."
    )

    plot_clusters(scaled_features, labels, "dbscan_clusters.png")
    result = cluster_profile(df, labels)

    result.to_csv(
        PROCESSED_DIR / "dbscan_customer_segments.csv",
        index=False,
    )

    return result, model


def export_data(df, features, scaled_features):
    title("Data Export")

    df.to_csv(PROCESSED_DIR / "mall_customers_processed.csv", index=False)
    features.to_csv(PROCESSED_DIR / "selected_features.csv", index=False)
    scaled_features.to_csv(
        PROCESSED_DIR / "scaled_features.csv",
        index=False,
    )

    print("Processed dataset and selected features have been exported.")
    print(f"Location: {PROCESSED_DIR}")


def main():
    title("Mall Customer Segmentation")

    df = load_data()

    if df is None:
        return

    features = None
    scaled_features = None
    latest_result = None
    latest_model = None

    while True:
        title("Main Menu")

        print("1. Dataset inspection")
        print("2. Exploratory data analysis")
        print("3. Select clustering features")
        print("4. Compare K-Means cluster counts")
        print("5. Run K-Means")
        print("6. Run Agglomerative Clustering")
        print("7. Run DBSCAN")
        print("8. Export processed data")
        print("9. Exit")

        selection = choose([
            "Dataset inspection",
            "Exploratory data analysis",
            "Select clustering features",
            "Compare K-Means cluster counts",
            "Run K-Means",
            "Run Agglomerative Clustering",
            "Run DBSCAN",
            "Export processed data",
            "Exit",
        ])

        if selection == 1:
            inspect_data(df)

        elif selection == 2:
            data_visualization(df)

        elif selection == 3:
            features, numeric_features, use_gender = select_features(df)
            scaled_features, scaler = prepare_features(features)

            print("\nSelected features:")
            print(", ".join(features.columns))
            print(f"Records: {len(scaled_features):,}")
            print("Feature scaling: StandardScaler")

        elif selection == 4:
            if scaled_features is None:
                print("Select clustering features first.")
            else:
                compare_kmeans(scaled_features)

        elif selection == 5:
            if scaled_features is None:
                print("Select clustering features first.")
            else:
                latest_result, latest_model = run_kmeans(
                    df,
                    scaled_features,
                )

        elif selection == 6:
            if scaled_features is None:
                print("Select clustering features first.")
            else:
                latest_result, latest_model = run_agglomerative(
                    df,
                    scaled_features,
                )

        elif selection == 7:
            if scaled_features is None:
                print("Select clustering features first.")
            else:
                latest_result, latest_model = run_dbscan(
                    df,
                    scaled_features,
                )

        elif selection == 8:
            if features is None or scaled_features is None:
                print("Select clustering features first.")
            else:
                export_data(df, features, scaled_features)

        elif selection == 9:
            print("Exiting Mall Customer Segmentation.")
            break

        pause()


if __name__ == "__main__":
    main()
