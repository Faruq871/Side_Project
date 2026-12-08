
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

DATASET_ID = "rohan0301/unsupervised-learning-on-country-data"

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

        if not 0 <= file_index < len(local_files):
            raise ValueError("Invalid file selection.")

        file_path = local_files[file_index]
    else:
        print("\nDownloading dataset from Kaggle...")
        dataset_path = Path(kagglehub.dataset_download(DATASET_ID))
        csv_files = list(dataset_path.rglob("*.csv"))

        if not csv_files:
            raise FileNotFoundError("No CSV file was found in the downloaded dataset.")

        file_path = next(
            (file for file in csv_files if "country" in file.name.lower()),
            csv_files[0]
        )

    print(f"\nLoading: {file_path.name}")
    return pd.read_csv(file_path)


def normalize_columns(df):
    data = df.copy()
    data.columns = data.columns.str.strip().str.lower()

    aliases = {
        "country_name": "country",
        "life_expectancy": "life_expec",
        "life_expect": "life_expec",
        "gdp_per_capita": "gdpp",
        "child_mortality": "child_mort"
    }

    data = data.rename(columns=aliases)

    if "country" not in data.columns:
        raise ValueError("The dataset must contain a country column.")

    return data


def inspect_data(df):
    print("\nDataset Overview")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print(f"Duplicate country names: {df['country'].duplicated().sum():,}")

    print("\nColumn Information")
    df.info()

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDescriptive Statistics")
    print(df.describe(include="all").T)


def clean_data(df):
    data = normalize_columns(df)
    data["country"] = data["country"].astype("string").str.strip()
    data = data.dropna(subset=["country"])
    data = data[data["country"] != ""]

    data = data.drop_duplicates(subset=["country"], keep="first")

    feature_columns = [column for column in data.columns if column != "country"]

    for column in feature_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data[feature_columns] = data[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    feature_columns = [
        column for column in feature_columns
        if not data[column].isna().all()
    ]

    if not feature_columns:
        raise ValueError("No usable numeric features were found.")

    data = data[["country"] + feature_columns].copy()

    imputer = SimpleImputer(strategy="median")
    data[feature_columns] = imputer.fit_transform(data[feature_columns])

    non_constant = data[feature_columns].nunique() > 1
    feature_columns = non_constant[non_constant].index.tolist()

    if not feature_columns:
        raise ValueError("No non-constant numeric features remain.")

    data = data[["country"] + feature_columns].reset_index(drop=True)

    data.to_csv(PROCESSED_DIR / "cleaned_country_data.csv", index=False)

    print("\nCleaning Summary")
    print(f"Countries retained: {len(data)}")
    print(f"Numeric features retained: {len(feature_columns)}")
    print(f"Missing values after cleaning: {data.isna().sum().sum()}")

    return data, feature_columns


def explore_data(df, features):
    numeric_data = df[features]

    print("\nDescriptive Statistics")
    print(numeric_data.describe().T)

    print("\nCorrelation Matrix")
    correlation = numeric_data.corr()
    print(correlation.round(2))

    plt.figure(figsize=(11, 8))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Country Indicators Correlation")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_matrix.png", dpi=300)
    plt.show()

    numeric_data.hist(figsize=(14, 10), bins=20)
    plt.suptitle("Country Indicator Distributions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_distributions.png", dpi=300)
    plt.show()

    for column in ["income", "gdpp", "child_mort", "life_expec"]:
        if column in numeric_data.columns:
            plt.figure(figsize=(9, 5))
            sns.histplot(numeric_data[column], kde=True)
            plt.title(f"Distribution of {column}")
            plt.tight_layout()
            plt.savefig(FIGURE_DIR / f"{column}_distribution.png", dpi=300)
            plt.show()


def prepare_features(df, features):
    print("\nAvailable Features")
    for index, column in enumerate(features, 1):
        print(f"{index}. {column}")

    print("\nFeature Selection")
    print("1. Use all numeric features")
    print("2. Select specific features")

    choice = input("Select an option: ").strip()

    if choice == "2":
        raw_selection = input("Enter feature numbers separated by commas: ")
        indices = [int(value.strip()) - 1 for value in raw_selection.split(",")]

        if any(index < 0 or index >= len(features) for index in indices):
            raise ValueError("Invalid feature selection.")

        selected = list(dict.fromkeys(features[index] for index in indices))
    else:
        selected = features.copy()

    if not selected:
        raise ValueError("At least one feature must be selected.")

    selected_data = df[selected].copy()

    log_choice = input(
        "\nApply log1p transformation to non-negative features? (y/n): "
    ).strip().lower()

    if log_choice == "y":
        for column in selected_data.columns:
            if (selected_data[column] >= 0).all():
                selected_data[column] = np.log1p(selected_data[column])

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(selected_data)

    print(f"\nSelected features: {', '.join(selected)}")
    print(f"Countries prepared: {len(scaled_data)}")

    return selected_data, scaled_data


def evaluate_clusters(data, labels):
    labels = np.asarray(labels)

    valid = labels != -1
    evaluation_data = data[valid]
    evaluation_labels = labels[valid]

    cluster_count = len(np.unique(evaluation_labels))

    if cluster_count < 2 or cluster_count >= len(evaluation_labels):
        return np.nan

    return silhouette_score(evaluation_data, evaluation_labels)


def evaluate_kmeans(data):
    maximum_k = min(10, len(data) - 1)

    if maximum_k < 2:
        raise ValueError("At least three countries are required.")

    results = []

    for k in range(2, maximum_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(data)

        results.append({
            "n_clusters": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette_score(data, labels)
        })

    results = pd.DataFrame(results)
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
    plt.plot(
        results["n_clusters"],
        results["silhouette_score"],
        marker="o"
    )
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
    results = evaluate_kmeans(data)

    default_k = int(
        results.loc[results["silhouette_score"].idxmax(), "n_clusters"]
    )

    raw_k = input(f"\nEnter the number of clusters [{default_k}]: ").strip()
    k = int(raw_k) if raw_k else default_k

    if not 2 <= k < len(data):
        raise ValueError("Invalid number of clusters.")

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(data)

    return model, labels


def run_agglomerative(data):
    k = int(input("Enter the number of clusters [3]: ").strip() or "3")

    if not 2 <= k < len(data):
        raise ValueError("Invalid number of clusters.")

    linkage = input(
        "Linkage (ward, complete, average) [ward]: "
    ).strip().lower() or "ward"

    if linkage not in ["ward", "complete", "average"]:
        raise ValueError("Unsupported linkage method.")

    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    labels = model.fit_predict(data)

    return model, labels


def run_dbscan(data):
    eps = float(input("Enter eps [1.5]: ").strip() or "1.5")
    min_samples = int(input("Enter min_samples [5]: ").strip() or "5")

    if eps <= 0 or min_samples < 1:
        raise ValueError("Invalid DBSCAN parameters.")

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
        s=70
    )

    title = "Country Clustering"
    if not np.isnan(explained):
        title += f" (PCA explained variance: {explained:.1%})"

    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "cluster_visualization.png", dpi=300)
    plt.show()


def create_cluster_profile(df, features, labels):
    result = df[["country"] + features].copy()
    result["cluster"] = labels

    profile = result.groupby("cluster")[features].agg(
        ["mean", "median", "count"]
    )

    sizes = result["cluster"].value_counts().sort_index()

    profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv")
    sizes.to_csv(OUTPUT_DIR / "cluster_sizes.csv", header=["country_count"])

    print("\nCluster Sizes")
    print(sizes)

    print("\nCluster Profiles")
    print(profile)

    for cluster in sorted(result["cluster"].unique()):
        countries = result.loc[
            result["cluster"] == cluster, "country"
        ].tolist()

        print(f"\nCluster {cluster} ({len(countries)} countries)")
        print(", ".join(countries))

    return result


def run_clustering(df, features, selected_features, scaled_data):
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
    cluster_count = len(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))

    print(f"\nAlgorithm: {algorithm}")
    print(f"Number of clusters: {cluster_count}")
    print(f"Noise observations: {noise_count}")

    if np.isnan(score):
        print("Silhouette Score: Not available")
    else:
        print(f"Silhouette Score: {score:.4f}")

    result = create_cluster_profile(df, selected_features, labels)
    visualize_clusters(scaled_data, labels)

    result.to_csv(OUTPUT_DIR / "country_segments.csv", index=False)

    print(f"\nResults saved to: {OUTPUT_DIR}")


def main():
    print("\nUnsupervised Learning on Country Data")

    df = normalize_columns(load_data())

    while True:
        print("\nMain Menu")
        print("1. Inspect dataset")
        print("2. Clean dataset")
        print("3. Exploratory data analysis")
        print("4. Run country clustering")
        print("5. Exit")

        choice = input("\nSelect an option: ").strip()

        try:
            if choice == "1":
                inspect_data(df)

            elif choice == "2":
                cleaned, features = clean_data(df)
                print("\nCleaned Dataset Preview")
                print(cleaned.head())

            elif choice == "3":
                cleaned, features = clean_data(df)
                explore_data(cleaned, features)

            elif choice == "4":
                cleaned, features = clean_data(df)
                selected, scaled = prepare_features(cleaned, features)
                run_clustering(cleaned, features, selected.columns.tolist(), scaled)

            elif choice == "5":
                print("\nProgram closed.")
                break

            else:
                print("Invalid selection. Please try again.")

        except (ValueError, IndexError) as error:
            print(f"\nInput error: {error}")
        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
