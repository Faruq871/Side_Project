
from pathlib import Path
import re
import warnings
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATASET_ID = "lakshmi25npathi/online-retail-dataset"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "exclude_cancellations": True,
    "exclude_nonpositive_quantity": True,
    "exclude_nonpositive_price": True,
    "duplicates": "Remove Exact Duplicate Rows"
}

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country"
]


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


def canonicalize_columns(df):
    aliases = {
        "invoiceno": "InvoiceNo",
        "invoice": "InvoiceNo",
        "stockcode": "StockCode",
        "description": "Description",
        "quantity": "Quantity",
        "invoicedate": "InvoiceDate",
        "unitprice": "UnitPrice",
        "price": "UnitPrice",
        "customerid": "CustomerID",
        "country": "Country"
    }

    rename = {}

    for column in df.columns:
        key = re.sub(r"[^a-z0-9]", "", str(column).lower())
        if key in aliases:
            rename[column] = aliases[key]

    df = df.rename(columns=rename)

    required = [
        "InvoiceNo", "StockCode", "Quantity",
        "InvoiceDate", "UnitPrice"
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for column in ["Description", "CustomerID", "Country"]:
        if column not in df.columns:
            df[column] = pd.NA

    df = df[REQUIRED_COLUMNS].copy()

    df["InvoiceNo"] = df["InvoiceNo"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()

    df["Description"] = (
        df["Description"]
        .astype("string")
        .str.strip()
    )
    df["Description"] = df["Description"].replace("", pd.NA)

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        dayfirst=True,
        errors="coerce"
    )

    customer_numeric = pd.to_numeric(
        df["CustomerID"],
        errors="coerce"
    )

    df["CustomerID"] = customer_numeric.map(
        lambda value: str(int(value)) if pd.notna(value) and value.is_integer() else pd.NA
    )

    df["Country"] = df["Country"].astype("string").str.strip()
    df["Country"] = df["Country"].replace("", pd.NA)

    return df


def remove_cross_sheet_duplicates(frames):
    if len(frames) <= 1:
        return frames[0] if frames else pd.DataFrame()

    seen = set()
    cleaned_frames = []
    removed = 0

    for sheet_name, frame in frames:
        signature = pd.util.hash_pandas_object(
            frame[REQUIRED_COLUMNS],
            index=False
        ).to_numpy()

        keep = np.array([value not in seen for value in signature])

        removed += int((~keep).sum())
        cleaned_frames.append(frame.loc[keep].copy())
        seen.update(signature[keep].tolist())

        print(
            f"Loaded sheet '{sheet_name}': "
            f"{len(frame):,} rows, {int((~keep).sum()):,} cross-sheet duplicates removed"
        )

    print(f"\nTotal cross-sheet duplicate rows removed: {removed:,}")

    return pd.concat(cleaned_frames, ignore_index=True)


def read_dataset_file(path):
    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        sheets = pd.read_excel(path, sheet_name=None)
        frames = []

        for sheet_name, sheet in sheets.items():
            try:
                frames.append((
                    sheet_name,
                    canonicalize_columns(sheet)
                ))
            except ValueError:
                print(f"Skipped unsupported sheet: {sheet_name}")

        if not frames:
            raise ValueError("No supported worksheet was found.")

        return remove_cross_sheet_duplicates(frames)

    if suffix == ".csv":
        try:
            df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin1", low_memory=False)

        return canonicalize_columns(df)

    raise ValueError(f"Unsupported dataset format: {suffix}")


def load_dataset():
    local_files = sorted(
        list(RAW_DIR.glob("*.csv")) +
        list(RAW_DIR.glob("*.xlsx")) +
        list(RAW_DIR.glob("*.xls"))
    )

    if local_files:
        print("\nAvailable local datasets:")

        for index, file in enumerate(local_files, 1):
            print(f"{index}. {file.name}")

        source = choose(
            "Select dataset source",
            ["Use Local Dataset", "Download from Kaggle"],
            "Use Local Dataset"
        )

        if source == "Use Local Dataset":
            index = ask_int("Dataset number", 1, 1, len(local_files))
            return read_dataset_file(local_files[index - 1])

    print("\nDownloading Online Retail II dataset from Kaggle...")

    download_path = Path(kagglehub.dataset_download(DATASET_ID))

    candidates = (
        list(download_path.rglob("*.xlsx")) +
        list(download_path.rglob("*.xls")) +
        list(download_path.rglob("*.csv"))
    )

    if not candidates:
        raise FileNotFoundError("No supported CSV or Excel file was found.")

    print("\nAvailable downloaded files:")

    for index, file in enumerate(candidates, 1):
        print(f"{index}. {file.name}")

    preferred = next(
        (
            index for index, file in enumerate(candidates, 1)
            if file.suffix.lower() == ".xlsx"
        ),
        1
    )

    index = ask_int(
        "Select dataset file",
        preferred,
        1,
        len(candidates)
    )

    source = candidates[index - 1]
    destination = RAW_DIR / source.name

    if source.resolve() != destination.resolve():
        destination.write_bytes(source.read_bytes())

    print(f"\nDataset saved to: {destination}")
    return read_dataset_file(destination)


def prepare_sales_data(df):
    data = df.copy()

    data = data.dropna(
        subset=["InvoiceNo", "StockCode", "Quantity", "UnitPrice", "InvoiceDate"]
    )

    data["InvoiceNo"] = data["InvoiceNo"].astype(str).str.strip()

    data["IsCancellation"] = (
        data["InvoiceNo"].str.upper().str.startswith("C")
    )

    data["IsReturn"] = data["Quantity"] < 0
    data["IsNonpositivePrice"] = data["UnitPrice"] <= 0

    if CONFIG["exclude_cancellations"]:
        data = data[~data["IsCancellation"]].copy()

    if CONFIG["exclude_nonpositive_quantity"]:
        data = data[data["Quantity"] > 0].copy()

    if CONFIG["exclude_nonpositive_price"]:
        data = data[data["UnitPrice"] > 0].copy()

    if CONFIG["duplicates"] == "Remove Exact Duplicate Rows":
        data = data.drop_duplicates(subset=REQUIRED_COLUMNS)

    data["Revenue"] = data["Quantity"] * data["UnitPrice"]

    data["ProductName"] = data["Description"].fillna(
        data["StockCode"].astype(str)
    )

    data["YearMonth"] = (
        data["InvoiceDate"].dt.to_period("M").astype(str)
    )

    data["Weekday"] = data["InvoiceDate"].dt.day_name()

    data["Hour"] = data["InvoiceDate"].dt.hour

    return data.reset_index(drop=True)


def configure_cleaning():
    title("DATA CLEANING CONFIGURATION")

    CONFIG["exclude_cancellations"] = (
        choose(
            "Exclude cancellation invoices",
            ["Yes", "No"],
            "Yes" if CONFIG["exclude_cancellations"] else "No"
        ) == "Yes"
    )

    CONFIG["exclude_nonpositive_quantity"] = (
        choose(
            "Exclude nonpositive quantities",
            ["Yes", "No"],
            "Yes" if CONFIG["exclude_nonpositive_quantity"] else "No"
        ) == "Yes"
    )

    CONFIG["exclude_nonpositive_price"] = (
        choose(
            "Exclude nonpositive unit prices",
            ["Yes", "No"],
            "Yes" if CONFIG["exclude_nonpositive_price"] else "No"
        ) == "Yes"
    )

    CONFIG["duplicates"] = choose(
        "Duplicate handling",
        ["Keep Exact Duplicate Rows", "Remove Exact Duplicate Rows"],
        CONFIG["duplicates"]
    )

    print("\nData cleaning configuration updated.")


def profile_dataset(raw, sales):
    title("DATASET PROFILING")

    print(f"Original rows: {len(raw):,}")
    print(f"Prepared sales rows: {len(sales):,}")
    print(f"Original columns: {raw.shape[1]}")

    print("\nData types:")
    print(raw.dtypes)

    print("\nMissing values:")
    print(raw.isna().sum().sort_values(ascending=False))

    print(f"\nExact duplicate rows: {raw.duplicated(subset=REQUIRED_COLUMNS).sum():,}")

    cancellations = raw["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    returns = raw["Quantity"] < 0

    print(f"\nCancellation lines: {cancellations.sum():,}")
    print(f"Negative-quantity lines: {returns.sum():,}")

    print("\nTransaction summary:")
    print(f"Unique invoices: {sales['InvoiceNo'].nunique():,}")
    print(f"Unique products: {sales['StockCode'].nunique():,}")
    print(f"Known customers: {sales['CustomerID'].nunique():,}")
    print(f"Countries: {sales['Country'].nunique():,}")

    if not sales.empty:
        print("\nDate range:")
        print(f"Start: {sales['InvoiceDate'].min()}")
        print(f"End: {sales['InvoiceDate'].max()}")

        print("\nSales summary:")
        print(sales[["Quantity", "UnitPrice", "Revenue"]].describe().T)


def cancellation_analysis(raw):
    title("CANCELLATION AND RETURN ANALYSIS")

    data = raw.copy()

    data["IsCancellation"] = (
        data["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    )
    data["IsReturn"] = data["Quantity"] < 0

    cancellation_rows = data[data["IsCancellation"]]
    return_rows = data[data["IsReturn"] & ~data["IsCancellation"]]

    print(f"Cancellation line items: {len(cancellation_rows):,}")
    print(f"Cancelled invoices: {cancellation_rows['InvoiceNo'].nunique():,}")
    print(f"Negative quantity lines: {len(return_rows):,}")
    print(f"Return-related invoices: {return_rows['InvoiceNo'].nunique():,}")

    cancellation_value = (
        cancellation_rows["Quantity"] * cancellation_rows["UnitPrice"]
    ).sum()

    return_value = (
        return_rows["Quantity"] * return_rows["UnitPrice"]
    ).sum()

    print(f"\nCancellation line value: {cancellation_value:,.2f} GBP")
    print(f"Negative quantity line value: {return_value:,.2f} GBP")

    by_month = (
        data[data["IsCancellation"] | data["IsReturn"]]
        .dropna(subset=["InvoiceDate"])
        .assign(
            Month=lambda x: x["InvoiceDate"].dt.to_period("M").astype(str)
        )
        .groupby("Month")
        .agg(
            Cancellation_Lines=("IsCancellation", "sum"),
            Return_Lines=("IsReturn", "sum")
        )
        .reset_index()
    )

    if not by_month.empty:
        by_month.to_csv(
            OUTPUT_DIR / "cancellation_return_analysis.csv",
            index=False
        )

        print("\nMonthly cancellation and return lines:")
        print(by_month.to_string(index=False))


def run_sales_overview(sales):
    title("SALES OVERVIEW")

    if sales.empty:
        print("No sales records are available under the current cleaning settings.")
        return

    total_revenue = sales["Revenue"].sum()
    total_units = sales["Quantity"].sum()
    total_invoices = sales["InvoiceNo"].nunique()
    known_customers = sales["CustomerID"].nunique()
    unique_products = sales["StockCode"].nunique()

    print(f"Total revenue: GBP {total_revenue:,.2f}")
    print(f"Units sold: {total_units:,.0f}")
    print(f"Unique invoices: {total_invoices:,}")
    print(f"Known customers: {known_customers:,}")
    print(f"Unique products: {unique_products:,}")

    print(
        f"Average order value: GBP "
        f"{total_revenue / total_invoices:,.2f}"
        if total_invoices else "Average order value: unavailable"
    )

    print(
        f"Average revenue per known customer: GBP "
        f"{total_revenue / known_customers:,.2f}"
        if known_customers else "Average revenue per known customer: unavailable"
    )

    monthly = (
        sales.groupby("YearMonth")
        .agg(
            Revenue=("Revenue", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            Units=("Quantity", "sum")
        )
        .reset_index()
    )

    monthly.to_csv(OUTPUT_DIR / "monthly_sales_summary.csv", index=False)

    plt.figure(figsize=(12, 5))
    sns.lineplot(data=monthly, x="YearMonth", y="Revenue", marker="o")
    plt.title("Monthly Revenue")
    plt.xlabel("Month")
    plt.ylabel("Revenue (GBP)")
    plt.xticks(rotation=45)
    save_figure("monthly_revenue.png")

    plt.figure(figsize=(12, 5))
    sns.lineplot(data=monthly, x="YearMonth", y="Invoices", marker="o")
    plt.title("Monthly Invoice Count")
    plt.xlabel("Month")
    plt.ylabel("Number of Invoices")
    plt.xticks(rotation=45)
    save_figure("monthly_invoices.png")

    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    weekday = (
        sales.groupby("Weekday")["InvoiceNo"]
        .nunique()
        .reindex(weekday_order)
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(x=weekday.index, y=weekday.values)
    plt.title("Invoices by Weekday")
    plt.xlabel("Weekday")
    plt.ylabel("Number of Invoices")
    plt.xticks(rotation=30)
    save_figure("weekday_invoices.png")


def get_product_summary(sales):
    def best_description(values):
        mode = values.dropna().mode()
        return mode.iloc[0] if not mode.empty else "Unknown"

    return (
        sales.groupby("StockCode")
        .agg(
            Product=("ProductName", best_description),
            Units_Sold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            Average_Unit_Price=("UnitPrice", "mean")
        )
        .reset_index()
    )


def product_analysis(sales):
    title("PRODUCT PERFORMANCE ANALYSIS")

    summary = get_product_summary(sales)

    metric = choose(
        "Rank products by",
        ["Revenue", "Units Sold", "Invoice Count"],
        "Revenue"
    )

    column = {
        "Revenue": "Revenue",
        "Units Sold": "Units_Sold",
        "Invoice Count": "Invoices"
    }[metric]

    result = summary.sort_values(column, ascending=False)
    top_n = ask_int("Number of products to display", 20, 1, len(result))
    result = result.head(top_n)

    result.to_csv(OUTPUT_DIR / "product_performance.csv", index=False)

    print(result.to_string(index=False))

    plt.figure(figsize=(11, 7))
    sns.barplot(data=result, x=column, y="Product")
    plt.title(f"Top {top_n} Products by {metric}")
    save_figure("product_performance.png")


def country_analysis(sales):
    title("COUNTRY PERFORMANCE ANALYSIS")

    result = (
        sales.groupby("Country", dropna=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Quantity", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique")
        )
        .reset_index()
        .sort_values("Revenue", ascending=False)
    )

    result.to_csv(OUTPUT_DIR / "country_performance.csv", index=False)

    top_n = min(15, len(result))
    top = result.head(top_n)

    print(top.to_string(index=False))

    plt.figure(figsize=(11, 7))
    sns.barplot(data=top, x="Revenue", y="Country")
    plt.title(f"Top {top_n} Countries by Revenue")
    save_figure("country_performance.png")


def calculate_rfm(sales):
    data = sales.dropna(subset=["CustomerID"]).copy()

    if data.empty:
        raise ValueError("No customer identifiers are available for RFM analysis.")

    reference_date = data["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        data.groupby("CustomerID")
        .agg(
            Last_Purchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum")
        )
        .reset_index()
    )

    rfm["Recency"] = (
        reference_date - rfm["Last_Purchase"]
    ).dt.days

    rfm = rfm[
        (rfm["Frequency"] > 0) &
        (rfm["Monetary"] > 0)
    ].copy()

    if len(rfm) < 5:
        raise ValueError("At least five customers are required for RFM scoring.")

    rfm["R_Score"] = pd.qcut(
        rfm["Recency"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1]
    ).astype(int)

    rfm["F_Score"] = pd.qcut(
        rfm["Frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["M_Score"] = pd.qcut(
        rfm["Monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str) +
        rfm["F_Score"].astype(str) +
        rfm["M_Score"].astype(str)
    )

    def assign_segment(row):
        r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]

        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        if f >= 4 and m >= 3:
            return "Loyal Customers"
        if r >= 4 and f >= 2:
            return "Potential Loyalists"
        if r <= 2 and f >= 3:
            return "At Risk"
        if r <= 2 and f <= 2:
            return "Hibernating"
        if m >= 4:
            return "Big Spenders"
        return "Regular Customers"

    rfm["Segment"] = rfm.apply(assign_segment, axis=1)

    rfm["Average_Order_Value"] = (
        rfm["Monetary"] / rfm["Frequency"]
    )

    return rfm


def run_rfm_analysis(sales):
    title("CUSTOMER RFM ANALYSIS")

    rfm = calculate_rfm(sales)

    rfm = rfm.sort_values("Monetary", ascending=False)
    rfm.to_csv(OUTPUT_DIR / "customer_rfm.csv", index=False)

    print(f"Customers analyzed: {len(rfm):,}")
    print("\nCustomer segment distribution:")
    print(rfm["Segment"].value_counts())

    print("\nRFM segment summary:")
    summary = (
        rfm.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Monetary=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum")
        )
        .round(2)
        .sort_values("Total_Revenue", ascending=False)
    )

    print(summary.to_string())

    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=rfm,
        y="Segment",
        order=rfm["Segment"].value_counts().index
    )
    plt.title("Customer Segment Distribution")
    save_figure("customer_segments.png")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=rfm,
        x="Frequency",
        y="Monetary",
        hue="Segment"
    )
    plt.title("Customer Frequency vs Monetary Value")
    save_figure("rfm_frequency_monetary.png")

    return rfm


def run_kmeans_segmentation(sales):
    title("K-MEANS CUSTOMER SEGMENTATION")

    rfm = calculate_rfm(sales)

    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    scaled = StandardScaler().fit_transform(features)

    n_clusters = ask_int(
        "Number of clusters",
        4,
        2,
        min(10, len(rfm) - 1)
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

    rfm["Cluster"] = labels
    rfm.to_csv(OUTPUT_DIR / "customer_kmeans_segments.csv", index=False)

    print(f"Silhouette score: {score:.4f}")
    print("\nCluster sizes:")
    print(rfm["Cluster"].value_counts().sort_index())

    cluster_summary = (
        rfm.groupby("Cluster")
        .agg(
            Customers=("CustomerID", "count"),
            Recency=("Recency", "mean"),
            Frequency=("Frequency", "mean"),
            Monetary=("Monetary", "mean")
        )
        .round(2)
    )

    print("\nCluster summary:")
    print(cluster_summary.to_string())

    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(scaled)

    plot_data = pd.DataFrame({
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1],
        "Cluster": labels.astype(str)
    })

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=plot_data,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        s=30
    )
    plt.title("RFM Customer Clusters")
    save_figure("customer_kmeans_clusters.png")

    joblib.dump(
        {
            "scaler": StandardScaler().fit(features),
            "model": model,
            "features": ["Recency", "Frequency", "Monetary"]
        },
        OUTPUT_DIR / "customer_kmeans_model.joblib"
    )

    print("\nModel saved to outputs/customer_kmeans_model.joblib")


def export_data(sales):
    title("DATA EXPORT")

    export_type = choose(
        "Select export type",
        [
            "Cleaned Sales Records",
            "Product Performance",
            "Country Performance",
            "Customer RFM"
        ],
        "Cleaned Sales Records"
    )

    if export_type == "Cleaned Sales Records":
        result = sales.copy()
        filename = "online_retail_cleaned.csv"

    elif export_type == "Product Performance":
        result = get_product_summary(sales)
        filename = "product_performance.csv"

    elif export_type == "Country Performance":
        result = (
            sales.groupby("Country", dropna=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Invoices=("InvoiceNo", "nunique"),
                Customers=("CustomerID", "nunique")
            )
            .reset_index()
        )
        filename = "country_performance.csv"

    else:
        result = calculate_rfm(sales)
        filename = "customer_rfm.csv"

    path = PROCESSED_DIR / filename
    result.to_csv(path, index=False)

    print(f"\nExported: {path}")
    print(f"Rows: {len(result):,}")
    print(f"Columns: {result.shape[1]}")


def main():
    title("ONLINE RETAIL CUSTOMER ANALYTICS")

    try:
        raw = load_dataset()
    except Exception as error:
        print(f"Dataset loading failed: {error}")
        return

    print(f"\nDataset loaded: {len(raw):,} rows and {raw.shape[1]} columns.")

    while True:
        action = choose(
            "Main Menu",
            [
                "Dataset Profiling",
                "Configure Data Cleaning",
                "Sales Overview",
                "Cancellation and Return Analysis",
                "Product Performance Analysis",
                "Country Performance Analysis",
                "Customer RFM Analysis",
                "K-Means Customer Segmentation",
                "Export Data",
                "Exit"
            ],
            "Dataset Profiling"
        )

        try:
            sales = prepare_sales_data(raw)

            if action == "Dataset Profiling":
                profile_dataset(raw, sales)

            elif action == "Configure Data Cleaning":
                configure_cleaning()

            elif action == "Sales Overview":
                run_sales_overview(sales)

            elif action == "Cancellation and Return Analysis":
                cancellation_analysis(raw)

            elif action == "Product Performance Analysis":
                product_analysis(sales)

            elif action == "Country Performance Analysis":
                country_analysis(sales)

            elif action == "Customer RFM Analysis":
                run_rfm_analysis(sales)

            elif action == "K-Means Customer Segmentation":
                run_kmeans_segmentation(sales)

            elif action == "Export Data":
                export_data(sales)

            elif action == "Exit":
                print("\nThank you for using Online Retail Customer Analytics.")
                break

        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
