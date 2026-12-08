
from pathlib import Path
from time import perf_counter
import warnings
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATASET_ID = "heeraldedhia/groceries-dataset"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "algorithm": "FP-Growth",
    "min_support": 0.005,
    "min_confidence": 0.20,
    "min_lift": 1.0,
    "max_len": 3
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


def ask_float(prompt, default, minimum=0.0, maximum=1.0, inclusive_min=False):
    while True:
        value = input(f"{prompt} [{default}]: ").strip()

        if not value:
            return default

        try:
            number = float(value)
            valid_min = number >= minimum if inclusive_min else number > minimum

            if valid_min and number <= maximum:
                return number
        except ValueError:
            pass

        print("Enter a valid numeric value.")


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

    column_mapping = {
        "member_number": "Member_number",
        "membernumber": "Member_number",
        "date": "Date",
        "itemdescription": "itemDescription",
        "item_description": "itemDescription"
    }

    df.columns = [
        column_mapping.get(str(column).strip().lower(), str(column).strip())
        for column in df.columns
    ]

    required = ["Member_number", "Date", "itemDescription"]
    missing_columns = [column for column in required if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[required].copy()

    df["Member_number"] = df["Member_number"].astype("string").str.strip()
    df["itemDescription"] = (
        df["itemDescription"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    parsed_dates = pd.to_datetime(
        df["Date"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    invalid_dates = parsed_dates.isna()

    if invalid_dates.any():
        parsed_dates.loc[invalid_dates] = pd.to_datetime(
            df.loc[invalid_dates, "Date"],
            dayfirst=True,
            errors="coerce"
        )

    df["Date"] = parsed_dates

    df = df.dropna(subset=required)
    df = df[
        (df["Member_number"] != "") &
        (df["itemDescription"] != "")
    ].copy()

    df["Member_number"] = df["Member_number"].astype(str)
    df["itemDescription"] = df["itemDescription"].astype(str)

    if df.empty:
        raise ValueError("No valid transaction records remain after cleaning.")

    return df


def load_dataset():
    local_files = sorted(RAW_DIR.glob("*.csv"))

    if local_files:
        print("\nLocal CSV files:")

        for index, file in enumerate(local_files, 1):
            print(f"{index}. {file.name}")

        source = choose(
            "Select dataset source",
            ["Use Local Dataset", "Download from Kaggle"],
            "Use Local Dataset"
        )

        if source == "Use Local Dataset":
            index = ask_int("Dataset number", 1, 1, len(local_files))
            selected_file = local_files[index - 1]
            return normalize_dataset(pd.read_csv(selected_file))

    print("\nDownloading dataset from Kaggle...")

    download_path = Path(kagglehub.dataset_download(DATASET_ID))
    csv_files = list(download_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")

    source = next(
        (
            file for file in csv_files
            if "groceries" in file.name.lower()
        ),
        csv_files[0]
    )

    destination = RAW_DIR / source.name

    if source.resolve() != destination.resolve():
        destination.write_bytes(source.read_bytes())

    print(f"Dataset saved to: {destination}")
    return normalize_dataset(pd.read_csv(destination))


def build_transactions(df):
    title("TRANSACTION RECONSTRUCTION")

    duplicate_count = df.duplicated(
        subset=["Member_number", "Date", "itemDescription"]
    ).sum()

    print(f"Repeated customer-date-item rows: {duplicate_count:,}")

    cleaned = df.drop_duplicates(
        subset=["Member_number", "Date", "itemDescription"]
    ).copy()

    grouped = (
        cleaned.groupby(["Member_number", "Date"], sort=True)["itemDescription"]
        .agg(lambda items: sorted(set(items)))
    )

    transactions = grouped.tolist()

    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(
        transactions,
        sparse=True
    )

    basket = pd.DataFrame.sparse.from_spmatrix(
        encoded,
        index=grouped.index,
        columns=encoder.columns_
    )

    basket.index.names = ["Member_number", "Date"]

    print(f"Raw purchase rows: {len(df):,}")
    print(f"Clean purchase rows: {len(cleaned):,}")
    print(f"Reconstructed transactions: {len(basket):,}")
    print(f"Unique customers: {cleaned['Member_number'].nunique():,}")
    print(f"Unique products: {len(encoder.columns_):,}")

    return cleaned, grouped, basket


def profile_dataset(df, transactions, basket):
    title("DATASET PROFILING")

    print(f"Purchase rows: {len(df):,}")
    print(f"Customers: {df['Member_number'].nunique():,}")
    print(f"Products: {df['itemDescription'].nunique():,}")
    print(f"Transactions: {len(transactions):,}")

    print("\nDate range:")
    print(f"Start: {df['Date'].min().date()}")
    print(f"End: {df['Date'].max().date()}")

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicate purchase rows:")
    print(df.duplicated(
        subset=["Member_number", "Date", "itemDescription"]
    ).sum())

    basket_sizes = transactions.map(len)

    print("\nBasket size statistics:")
    print(basket_sizes.describe())

    print("\nTop 10 products by purchase transactions:")
    print(basket.sum(axis=0).sort_values(ascending=False).head(10))


def configure_analysis():
    title("ANALYSIS CONFIGURATION")

    CONFIG["algorithm"] = choose(
        "Frequent itemset algorithm",
        ["Apriori", "FP-Growth"],
        CONFIG["algorithm"]
    )

    CONFIG["min_support"] = ask_float(
        "Minimum support (0 to 1)",
        CONFIG["min_support"],
        minimum=0,
        maximum=1
    )

    CONFIG["min_confidence"] = ask_float(
        "Minimum confidence (0 to 1)",
        CONFIG["min_confidence"],
        minimum=0,
        maximum=1,
        inclusive_min=True
    )

    CONFIG["min_lift"] = ask_float(
        "Minimum lift",
        CONFIG["min_lift"],
        minimum=0,
        maximum=1000
    )

    CONFIG["max_len"] = ask_int(
        "Maximum itemset length",
        CONFIG["max_len"],
        minimum=2,
        maximum=10
    )

    print("\nAnalysis configuration updated.")

    for key, value in CONFIG.items():
        print(f"{key}: {value}")


def run_eda(df, transactions, basket):
    title("EXPLORATORY DATA ANALYSIS")

    print("\nPurchase records:")
    print(df.head())

    print("\nTransaction examples:")
    for index, items in enumerate(transactions.head(5).tolist(), 1):
        print(f"{index}. {items}")

    item_counts = basket.sum(axis=0).sort_values(ascending=False).head(15)

    plt.figure(figsize=(10, 7))
    sns.barplot(
        x=item_counts.values,
        y=item_counts.index
    )
    plt.title("Top 15 Products by Transaction Count")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Product")
    save_figure("top_products.png")

    basket_sizes = transactions.map(len)

    plt.figure(figsize=(9, 5))
    sns.histplot(basket_sizes, bins=20, kde=True)
    plt.title("Basket Size Distribution")
    plt.xlabel("Number of Unique Products")
    plt.ylabel("Number of Transactions")
    save_figure("basket_size_distribution.png")

    transaction_frame = transactions.rename("items").reset_index()
    transaction_frame["Month"] = (
        transaction_frame["Date"].dt.to_period("M").astype(str)
    )

    monthly = transaction_frame.groupby("Month").size()

    plt.figure(figsize=(11, 5))
    sns.lineplot(x=monthly.index, y=monthly.values, marker="o")
    plt.title("Monthly Transaction Count")
    plt.xlabel("Month")
    plt.ylabel("Transactions")
    plt.xticks(rotation=45)
    save_figure("monthly_transactions.png")

    daily = transaction_frame.groupby(
        transaction_frame["Date"].dt.day_name()
    ).size()

    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    daily = daily.reindex(weekday_order)

    plt.figure(figsize=(9, 5))
    sns.barplot(x=daily.index, y=daily.values)
    plt.title("Transactions by Day of Week")
    plt.xlabel("Day")
    plt.ylabel("Transactions")
    plt.xticks(rotation=30)
    save_figure("transactions_by_weekday.png")


def run_top_items(basket):
    title("PRODUCT FREQUENCY ANALYSIS")

    top_n = ask_int(
        "Number of products to display",
        20,
        minimum=1,
        maximum=basket.shape[1]
    )

    counts = basket.sum(axis=0).sort_values(ascending=False).head(top_n)

    result = pd.DataFrame({
        "Product": counts.index,
        "Transaction Count": counts.values,
        "Support": counts.values / len(basket)
    })

    result.to_csv(OUTPUT_DIR / "product_frequency.csv", index=False)

    print(result.to_string(index=False))

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=result,
        x="Transaction Count",
        y="Product"
    )
    plt.title(f"Top {top_n} Products")
    save_figure("product_frequency.png")


def mine_frequent_itemsets(basket, algorithm=None):
    algorithm = algorithm or CONFIG["algorithm"]

    print(f"\nRunning {algorithm}...")

    start = perf_counter()

    if algorithm == "Apriori":
        itemsets = apriori(
            basket,
            min_support=CONFIG["min_support"],
            use_colnames=True,
            max_len=CONFIG["max_len"],
            low_memory=True
        )
    else:
        itemsets = fpgrowth(
            basket,
            min_support=CONFIG["min_support"],
            use_colnames=True,
            max_len=CONFIG["max_len"]
        )

    elapsed = perf_counter() - start

    if itemsets.empty:
        return itemsets, elapsed

    itemsets["length"] = itemsets["itemsets"].apply(len)

    return itemsets, elapsed


def format_itemsets(itemsets):
    result = itemsets.copy()

    result["Items"] = result["itemsets"].apply(
        lambda items: ", ".join(sorted(items))
    )

    return result.drop(columns=["itemsets"])


def run_frequent_itemsets(basket):
    title("FREQUENT ITEMSET MINING")

    itemsets, elapsed = mine_frequent_itemsets(basket)

    if itemsets.empty:
        print("No frequent itemsets were found.")
        print("Try lowering the minimum support.")
        return

    result = format_itemsets(itemsets)
    result = result.sort_values(
        ["support", "length"],
        ascending=[False, True]
    )

    result.to_csv(OUTPUT_DIR / "frequent_itemsets.csv", index=False)

    print(f"Frequent itemsets found: {len(result):,}")
    print(f"Execution time: {elapsed:.4f} seconds")
    print("\nTop frequent itemsets:")
    print(result.head(30).to_string(index=False))

    print("\nItemset counts by length:")
    print(result.groupby("length").size())


def run_association_rules(basket):
    title("ASSOCIATION RULE MINING")

    itemsets, elapsed = mine_frequent_itemsets(basket)

    if itemsets.empty or not itemsets["length"].ge(2).any():
        print("No frequent itemsets containing multiple products were found.")
        print("Try lowering minimum support or increasing maximum itemset length.")
        return

    rules = association_rules(
        itemsets,
        metric="confidence",
        min_threshold=CONFIG["min_confidence"],
        num_itemsets=len(basket)
    )

    if rules.empty:
        print("No association rules met the confidence threshold.")
        return

    rules = rules[rules["lift"] >= CONFIG["min_lift"]].copy()

    if rules.empty:
        print("No rules met the minimum lift threshold.")
        return

    rules = rules.sort_values(
        ["lift", "confidence", "support"],
        ascending=False
    )

    display = rules.copy()

    display["Antecedents"] = display["antecedents"].apply(
        lambda items: ", ".join(sorted(items))
    )

    display["Consequents"] = display["consequents"].apply(
        lambda items: ", ".join(sorted(items))
    )

    columns = [
        "Antecedents", "Consequents",
        "support", "confidence", "lift",
        "leverage", "conviction"
    ]

    display[columns].to_csv(
        OUTPUT_DIR / "association_rules.csv",
        index=False
    )

    print(f"Frequent itemset mining time: {elapsed:.4f} seconds")
    print(f"Rules found: {len(rules):,}")
    print("\nTop association rules:")
    print(display[columns].head(30).to_string(index=False))

    print("\nMetric interpretation:")
    print("Support: proportion of transactions containing both sides of the rule.")
    print("Confidence: proportion of antecedent transactions that also contain the consequent.")
    print("Lift: observed co-occurrence relative to independent occurrence.")
    print("Lift above 1 indicates positive association, not causation.")


def compare_algorithms(basket):
    title("APRIORI VS FP-GROWTH")

    results = []

    for algorithm in ["Apriori", "FP-Growth"]:
        itemsets, elapsed = mine_frequent_itemsets(basket, algorithm)

        results.append({
            "Algorithm": algorithm,
            "Frequent Itemsets": len(itemsets),
            "Execution Time (seconds)": elapsed
        })

    result = pd.DataFrame(results)
    result.to_csv(OUTPUT_DIR / "algorithm_comparison.csv", index=False)

    print(result.to_string(index=False))


def run_customer_analysis(df, transactions):
    title("CUSTOMER PURCHASING ANALYSIS")

    transaction_frame = transactions.rename("items").reset_index()
    transaction_frame["Basket Size"] = transaction_frame["items"].apply(len)

    summary = transaction_frame.groupby("Member_number").agg(
        Transactions=("Date", "count"),
        Total_Unique_Item_Purchases=("Basket Size", "sum"),
        Average_Basket_Size=("Basket Size", "mean"),
        First_Transaction=("Date", "min"),
        Last_Transaction=("Date", "max")
    ).reset_index()

    summary["Average_Basket_Size"] = summary["Average_Basket_Size"].round(2)

    summary = summary.sort_values(
        ["Transactions", "Total_Unique_Item_Purchases"],
        ascending=False
    )

    summary.to_csv(OUTPUT_DIR / "customer_purchase_summary.csv", index=False)

    print(f"Unique customers: {len(summary):,}")
    print("\nTop 20 customers by transaction count:")
    print(summary.head(20).to_string(index=False))

    plt.figure(figsize=(10, 6))
    sns.histplot(summary["Transactions"], bins=25)
    plt.title("Transactions per Customer")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Number of Customers")
    save_figure("customer_transaction_distribution.png")


def export_data(df, transactions, basket):
    title("DATA EXPORT")

    export_type = choose(
        "Select export type",
        [
            "Cleaned Purchase Records",
            "Transaction Matrix",
            "Frequent Itemsets",
            "Association Rules"
        ],
        "Transaction Matrix"
    )

    if export_type == "Cleaned Purchase Records":
        filename = "groceries_cleaned.csv"
        path = PROCESSED_DIR / filename
        df.to_csv(path, index=False)

    elif export_type == "Transaction Matrix":
        filename = "groceries_transaction_matrix.csv"
        path = PROCESSED_DIR / filename

        dense_basket = basket.sparse.to_dense().astype("uint8")
        dense_basket.reset_index().to_csv(path, index=False)

    elif export_type == "Frequent Itemsets":
        itemsets, _ = mine_frequent_itemsets(basket)

        if itemsets.empty:
            print("No frequent itemsets to export.")
            return

        result = format_itemsets(itemsets)
        filename = "frequent_itemsets.csv"
        path = PROCESSED_DIR / filename
        result.to_csv(path, index=False)

    else:
        itemsets, _ = mine_frequent_itemsets(basket)

        if itemsets.empty or not itemsets["length"].ge(2).any():
            print("No association rules can be generated.")
            return

        rules = association_rules(
            itemsets,
            metric="confidence",
            min_threshold=CONFIG["min_confidence"],
            num_itemsets=len(basket)
        )

        if rules.empty:
            print("No association rules are available.")
            return

        rules = rules[rules["lift"] >= CONFIG["min_lift"]].copy()

        if rules.empty:
            print("No rules meet the configured lift threshold.")
            return

        rules["antecedents"] = rules["antecedents"].apply(
            lambda items: ", ".join(sorted(items))
        )

        rules["consequents"] = rules["consequents"].apply(
            lambda items: ", ".join(sorted(items))
        )

        filename = "association_rules.csv"
        path = PROCESSED_DIR / filename
        rules.to_csv(path, index=False)

    print(f"\nExported: {path}")


def main():
    title("GROCERIES MARKET BASKET ANALYSIS")

    try:
        df = load_dataset()
        df, transactions, basket = build_transactions(df)
    except Exception as error:
        print(f"Dataset loading failed: {error}")
        return

    while True:
        action = choose(
            "Main Menu",
            [
                "Dataset Profiling",
                "Configure Analysis",
                "Exploratory Data Analysis",
                "Product Frequency Analysis",
                "Frequent Itemset Mining",
                "Association Rule Mining",
                "Compare Apriori and FP-Growth",
                "Customer Purchasing Analysis",
                "Export Data",
                "Exit"
            ],
            "Dataset Profiling"
        )

        try:
            if action == "Dataset Profiling":
                profile_dataset(df, transactions, basket)

            elif action == "Configure Analysis":
                configure_analysis()

            elif action == "Exploratory Data Analysis":
                run_eda(df, transactions, basket)

            elif action == "Product Frequency Analysis":
                run_top_items(basket)

            elif action == "Frequent Itemset Mining":
                run_frequent_itemsets(basket)

            elif action == "Association Rule Mining":
                run_association_rules(basket)

            elif action == "Compare Apriori and FP-Growth":
                compare_algorithms(basket)

            elif action == "Customer Purchasing Analysis":
                run_customer_analysis(df, transactions)

            elif action == "Export Data":
                export_data(df, transactions, basket)

            elif action == "Exit":
                print("\nThank you for using Groceries Market Basket Analysis.")
                break

        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
