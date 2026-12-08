from pathlib import Path
import warnings

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

DATASET_ID = "arjunbhasin2013/ccdata"

for directory in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def load_data():
    local_files = list(RAW_DIR.glob("*.csv"))

    if local_files:
        print("\nAvailable local files:")
        for index, file in enumerate(local_files, 1):
            print(f"{index}. {file.name}")

        choice = input("\nSelect a file number or press Enter for the first file: ").strip()
        file_index = int(choice) - 1 if choice else 0

        if file_index < 0 or file_index >= len(local_files):
            raise ValueError("Invalid file selection.")

        file_path = local_files[file_index]
    else:
        print("\nDownloading dataset from Kaggle...")
        dataset_path = Path(kagglehub.dataset_download(DATASET_ID))
        csv_files = list(dataset_path.rglob("*.csv"))

        if not csv_files:
            raise FileNotFoundError("No CSV file was found in the downloaded dataset.")

        file_path = csv_files[0]

    print(f"\nLoading: {file_path.name}")
    return pd.read_csv(file_path)


def inspect_data(df):
    print("\nDataset Overview")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    print("\nColumn Information")
    print(df.info())

    print("\nMissing Values")
    print(df.isnull().sum().sort_values(ascending=False))

    print("\nDescriptive Statistics")
    print(df.describe(include="all").T)


def clean_data(df):
    data = df.copy()
    data.columns = data.columns.str.strip().str.upper()

    if "CUST_ID" in data.columns:
        customer_ids = data["CUST_ID"].copy()
        data = data.drop(columns="CUST_ID")
    else:
        customer_ids = pd.Series(data.index, name="CUST_ID")

    data = data.drop_duplicates()

    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
    data = data[numeric_columns]

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(axis=1, how="all")

    if data.empty:
        raise ValueError("No usable numeric features were found.")

    imputer = SimpleImputer(strategy="median")
    data = pd.DataFrame(
        imputer.fit_transform(data),
        columns=data.columns,
        index=data.index
    )

    non_constant = data.nunique() > 1
    data = data.loc[:, non_constant]

    if data.empty:
        raise ValueError("No non-constant features remain after cleaning.")

    print("\nCleaning Summary")
    print(f"Usable rows: {len(data):,}")
    print(f"Usable features: {data.shape[1]}")

    data.to_csv(PROCESSED_DIR / "cleaned_data.csv", index=False)

    return data, customer_ids.loc[data.index].reset_index(drop=True)


def explore_data(df):
    print("\nFeature Distributions")
    print(df.describe().T)

    print("\nCorrelation Matrix")
    correlation = df.corr(numeric_only=True)
    print(correlation.round(2))

    plt.figure(figsize=(13, 9))
    sns.heatmap(correlation, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_matrix.png", dpi=300)
    plt.show()

    selected = df.select_dtypes(include=np.number).columns[:8]

    df[selected].hist(figsize=(14, 10), bins=30)
    plt.suptitle("Feature Distributions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_distributions.png", dpi=300)
    plt.show()


def prepare_features(df):
    print("\nFeature Preparation")
    print("1. Use all available numeric features")
    print("2. Exclude transaction frequency features")
    print("3. Use a custom feature selection")

    choice = input("Select an option: ").strip()

    frequency_features = [
        "BALANCE_FREQUENCY",
        "PURCHASES_FREQUENCY",
        "ONEOFF_PURCHASES_FREQUENCY",
        "PURCHASES_INSTALLMENTS_FREQUENCY",
        "CASH_ADVANCE_FREQUENCY",
        "PRC_FULL_PAYMENT"
    ]

    if choice == "2":
        selected = [column for column in df.columns if column not in frequency_features]
    elif choice == "3":
        print("\nAvailable features:")
        for index, column in enumerate(df.columns, 1):
            print(f"{index}. {column}")

        raw_selection = input("Enter feature numbers separated by commas: ")
        indices = [int(value.strip()) - 1 for value in raw_selection.split(",")]
        selected = [df.columns[index] for index in indices if 0 <= index < len(df.columns)]
    else:
        selected = df.columns.tolist()

    selected = list(dict.fromkeys(selected))

    if not selected:
        raise ValueError("No features were selected.")

    features = df[selected].copy()

    log_choice = input("\nApply log1p transformation to non-negative features? (y/n): ").strip().lower()

    if log_choice == "y":
        for column in features.columns:
            if (features[column] >= 0).all():
                features[column] = np.log1p(features[column])

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    print(f"\nSelected features: {len(selected)}")
    print(f"Prepared observations: {len(features):,}")

    return features, scaled_features


def evaluate_clusters(data, labels):
    labels = np.asarray(labels)
    unique_labels = set(labels)

    if -1 in unique_labels:
        valid = labels != -1
        evaluation_data = data[valid]
        evaluation_labels = labels[valid]
    else:
        evaluation_data = data
        evaluation_labels = labels

    cluster_count = len(set(evaluation_labels))

    if cluster_count < 2 or cluster_count >= len(evaluation_labels):
        return np.nan

    return silhouette_score(evaluation_data, evaluation_labels)


def find_optimal_k(data):
    maximum_k = min(10, len(data) - 1)

    if maximum_k < 2:
        raise ValueError("At least three observations are required.")

    inertias = []
    silhouette_scores = []

    for k in range(2, maximum_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(data)

        inertias.append(model.inertia_)
        silhouette_scores.append(silhouette_score(data, labels))

    results = pd.DataFrame({
        "n_clusters": range(2, maximum_k + 1),
        "inertia": inertias,
        "silhouette_score": silhouette_scores
    })

    results.to_csv(OUTPUT_DIR / "kmeans_evaluation.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(results["n_clusters"], results["inertia"], marker="o")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "elbow_method.png", dpi=300)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(results["n_clusters"], results["silhouette_score"], marker="o")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Silhouette Analysis")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "kmeans_silhouette.png", dpi=300)
    plt.show()

    print("\nK-Means Evaluation")
    print(results.to_string(index=False))

    return results


def run_kmeans(data):
    evaluation = find_optimal_k(data)
    default_k = int(evaluation.loc[evaluation["silhouette_score"].idxmax(), "n_clusters"])

    raw_k = input(f"\nEnter the number of clusters [{default_k}]: ").strip()
    k = int(raw_k) if raw_k else default_k

    if not 2 <= k < len(data):
        raise ValueError("The number of clusters must be between 2 and the number of observations minus one.")

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(data)

    return model, labels


def run_agglomerative(data):
    k = int(input("Enter the number of clusters: ").strip())

    if not 2 <= k < len(data):
        raise ValueError("Invalid number of clusters.")

    linkage = input("Linkage (ward, complete, average) [ward]: ").strip().lower() or "ward"

    if linkage not in ["ward", "complete", "average"]:
        raise ValueError("Unsupported linkage method.")

    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    labels = model.fit_predict(data)

    return model, labels


def run_dbscan(data):
    eps = float(input("Enter eps [0.8]: ").strip() or "0.8")
    min_samples = int(input("Enter min_samples [10]: ").strip() or "10")

    if eps <= 0 or min_samples < 1:
        raise ValueError("eps must be positive and min_samples must be at least 1.")

    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(data)

    return model, labels


def visualize_clusters(data, labels):
    if data.shape[1] >= 2:
        pca = PCA(n_components=2)
        coordinates = pca.fit_transform(data)
        explained = pca.explained_variance_ratio_.sum()
    else:
        coordinates = np.column_stack([data[:, 0], np.zeros(len(data))])
        explained = np.nan

    plot_data = pd.DataFrame({
        "Component 1": coordinates[:, 0],
        "Component 2": coordinates[:, 1],
        "Cluster": labels.astype(str)
    })

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=plot_data,
        x="Component 1",
        y="Component 2",
        hue="Cluster",
        palette="tab10",
        s=45,
        alpha=0.75
    )

    title = "Customer Segmentation"
    if not np.isnan(explained):
        title += f" (PCA explained variance: {explained:.1%})"

    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "cluster_visualization.png", dpi=300)
    plt.show()


def create_cluster_profile(original_data, labels):
    result = original_data.copy()
    result["CLUSTER"] = labels

    profile = result.groupby("CLUSTER").agg(["mean", "median", "count"])
    profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv")

    counts = result["CLUSTER"].value_counts().sort_index()
    counts.to_csv(OUTPUT_DIR / "cluster_sizes.csv", header=["customer_count"])

    print("\nCluster Sizes")
    print(counts)

    print("\nCluster Profiles")
    print(profile)

    return result


def save_results(original_data, customer_ids, labels):
    result = original_data.copy()
    result.insert(0, "CUST_ID", customer_ids.values)
    result["CLUSTER"] = labels

    result.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR}")


def run_clustering(original_data, scaled_data, customer_ids):
    print("\nClustering Algorithms")
    print("1. K-Means")
    print("2. Agglomerative Clustering")
    print("3. DBSCAN")

    choice = input("\nSelect an algorithm: ").strip()

    if choice == "1":
        model, labels = run_kmeans(scaled_data)
        algorithm = "K-Means"
    elif choice == "2":
        model, labels = run_agglomerative(scaled_data)
        algorithm = "Agglomerative Clustering"
    elif choice == "3":
        model, labels = run_dbscan(scaled_data)
        algorithm = "DBSCAN"
    else:
        print("Invalid selection.")
        return

    score = evaluate_clusters(scaled_data, labels)
    unique_labels = set(labels)
    cluster_count = len(unique_labels - {-1})
    noise_count = int(np.sum(labels == -1))

    print(f"\nAlgorithm: {algorithm}")
    print(f"Number of clusters: {cluster_count}")
    print(f"Noise observations: {noise_count}")
    print(f"Silhouette Score: {score:.4f}" if not np.isnan(score) else "Silhouette Score: Not available")

    result = create_cluster_profile(original_data, labels)
    visualize_clusters(scaled_data, labels)
    save_results(original_data, customer_ids, labels)


def main():
    print("\nCredit Card Customer Segmentation")
    print("=================================")

    df = load_data()

    while True:
        print("\nMain Menu")
        print("1. Inspect dataset")
        print("2. Clean dataset")
        print("3. Exploratory data analysis")
        print("4. Run clustering")
        print("5. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            inspect_data(df)

        elif choice == "2":
            cleaned, _ = clean_data(df)
            print("\nCleaned dataset preview")
            print(cleaned.head())

        elif choice == "3":
            cleaned, _ = clean_data(df)
            explore_data(cleaned)

        elif choice == "4":
            cleaned, customer_ids = clean_data(df)
            original_features, scaled_features = prepare_features(cleaned)
            run_clustering(original_features, scaled_features, customer_ids)

        elif choice == "5":
            print("\nProgram closed.")
            break

        else:
            print("Invalid selection. Please try again.")


if __name__ == "__main__":
    main()
