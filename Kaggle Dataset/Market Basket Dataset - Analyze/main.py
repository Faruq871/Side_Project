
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

DATASET_ID = "aslanahmedov/market-basket-analysis"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "exclude_cancellations": True,
    "exclude_nonpositive_rows": True,
    "duplicates": "Keep Exact Duplicate Rows",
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


def ask_float(prompt, default, minimum=0.0, maximum=1.0):
    while True:
        value = input(f"{prompt} [{default}]: ").strip()

        if not value:
            return default

        try:
            number = float(value)
            if minimum < number <= maximum:
                return number
        except ValueError:
            pass

        print(f"Enter a number greater than {minimum} and at most {maximum}.")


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


def normalize_columns(df):
    aliases = {
        "billno": "BillNo",
        "bill no": "BillNo",
        "bill_no": "BillNo",
        "invoice": "BillNo",
        "invoice no": "BillNo",
        "itemname": "Itemname",
        "item name": "Itemname",
        "item_name": "Itemname",
        "description": "Itemname",
        "quantity": "Quantity",
        "qty": "Quantity",
        "date": "Date",
        "invoicedate": "Date",
        "invoice date": "Date",
        "price": "Price",
        "unitprice": "Price",
        "unit price": "Price",
        "customerid": "CustomerID",
        "customer id": "CustomerID",
        "customer_id": "CustomerID",
        "country": "Country"
    }

    renamed = {}

    for column in df.columns:
        clean = str(column).replace("\ufeff", "").replace("ï»¿", "").strip()
        renamed[column] = aliases.get(clean.lower(), clean)

    return df.rename(columns=renamed)


def parse_numeric(series, decimal_comma=False):
    values = series.astype("string").str.strip()

    if decimal_comma:
        has_comma = values.str.contains(",", na=False)
        values.loc[has_comma] = (
            values.loc[has_comma]
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False)
        )

    return pd.to_numeric(values, errors="coerce")


def read_dataset_file(path):
    required = {"BillNo", "Itemname", "Quantity", "Date", "Price"}
    attempts = []

    for encoding in ["utf-8-sig", "latin1"]:
        for separator in [";", ",", "\t"]:
            try:
                frame = pd.read_csv(
                    path,
                    sep=separator,
                    encoding=encoding,
                    dtype=str,
                    low_memory=False
                )

                frame = normalize_columns(frame)

                if required.issubset(frame.columns):
                    attempts.append(frame)
                    break
            except Exception:
                continue

        if attempts:
            break

    if not attempts:
        raise ValueError(
            "Could not identify the required columns. "
            "Expected BillNo, Itemname, Quantity, Date, and Price."
        )

    df = attempts[0].copy()

    for column in ["CustomerID", "Country"]:
        if column not in df.columns:
            df[column] = pd.NA

    df["BillNo"] = df["BillNo"].astype("string").str.strip()
    df["Itemname"] = (
        df["Itemname"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["Quantity"] = parse_numeric(df["Quantity"])
    df["Price"] = parse_numeric(df["Price"], decimal_comma=True)
    df["CustomerID"] = parse_numeric(df["CustomerID"])

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    df["Country"] = df["Country"].astype("string").str.strip()

    df = df.replace([np.inf, -np.inf], np.nan)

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
            selected = local_files[index - 1]
            return read_dataset_file(selected)

    print("\nDownloading dataset from Kaggle...")

    download_path = Path(kagglehub.dataset_download(DATASET_ID))
    csv_files = list(download_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")

    source = next(
        (
            file for file in csv_files
            if "assignment" in file.name.lower()
            or "market" in file.name.lower()
        ),
        csv_files[0]
    )

    destination = RAW_DIR / source.name

    if source.resolve() != destination.resolve():
        destination.write_bytes(source.read_bytes())

    print(f"Dataset saved to: {destination}")
    return read_dataset_file(destination)


def prepare_sales_data(df):
    data = df.copy()

    data = data.dropna(subset=["BillNo", "Itemname", "Quantity", "Price"])
    data = data[
        (data["BillNo"].astype(str).str.strip() != "") &
        (data["Itemname"].astype(str).str.strip() != "")
    ].copy()

    data["BillNo"] = data["BillNo"].astype(str).str.strip()
    data["Itemname"] = data["Itemname"].astype(str).str.strip().str.upper()

    data["IsCancellation"] = data["BillNo"].str.upper().str.startswith("C")

    if CONFIG["exclude_cancellations"]:
        data = data[~data["IsCancellation"]].copy()

    if CONFIG["exclude_nonpositive_rows"]:
        data = data[
            (data["Quantity"] > 0) &
            (data["Price"] > 0)
        ].copy()

    if CONFIG["duplicates"] == "Remove Exact Duplicate Rows":
        data = data.drop_duplicates(
            subset=["BillNo", "Itemname", "Quantity", "Date", "Price"]
        )

    data["Revenue"] = data["Quantity"] * data["Price"]

    return data.reset_index(drop=True)


def configure_preprocessing():
    title("DATA CLEANING CONFIGURATION")

    CONFIG["exclude_cancellations"] = (
        choose(
            "Exclude cancelled invoices",
            ["Yes", "No"],
            "Yes" if CONFIG["exclude_cancellations"] else "No"
        ) == "Yes"
    )

    CONFIG["exclude_nonpositive_rows"] = (
        choose(
            "Exclude rows with nonpositive quantity or price",
            ["Yes", "No"],
            "Yes" if CONFIG["exclude_nonpositive_rows"] else "No"
        ) == "Yes"
    )

    CONFIG["duplicates"] = choose(
        "Duplicate handling",
        ["Keep Exact Duplicate Rows", "Remove Exact Duplicate Rows"],
        CONFIG["duplicates"]
    )

    print("\nData cleaning configuration updated.")


def configure_analysis():
    title("MARKET BASKET ANALYSIS CONFIGURATION")

    CONFIG["algorithm"] = choose(
        "Frequent itemset algorithm",
        ["Apriori", "FP-Growth"],
        CONFIG["algorithm"]
    )

    CONFIG["min_support"] = ask_float(
        "Minimum support",
        CONFIG["min_support"],
        minimum=0,
        maximum=1
    )

    CONFIG["min_confidence"] = ask_float(
        "Minimum confidence",
        CONFIG["min_confidence"],
        minimum=0,
        maximum=1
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


def profile_dataset(raw, sales):
    title("DATASET PROFILING")

    print(f"Original rows: {len(raw):,}")
    print(f"Prepared sales rows: {len(sales):,}")
    print(f"Unique invoices: {sales['BillNo'].nunique():,}")
    print(f"Unique products: {sales['Itemname'].nunique():,}")
    print(f"Unique customers: {sales['CustomerID'].nunique():,}")
    print(f"Countries: {sales['Country'].nunique():,}")

    print("\nOriginal missing values:")
    print(raw.isna().sum())

    print("\nOriginal data types:")
    print(raw.dtypes)

    print("\nQuantity summary:")
    print(raw["Quantity"].describe())

    print("\nPrice summary:")
    print(raw["Price"].describe())

    print("\nCancellation invoice count:")
    cancelled = raw["BillNo"].astype(str).str.upper().str.startswith("C")
    print(f"{cancelled.sum():,}")

    print("\nPrepared sales summary:")
    print(sales[["Quantity", "Price", "Revenue"]].describe().T)

    print("\nTop countries by invoice count:")
    print(
        sales.groupby("Country")["BillNo"]
        .nunique()
        .sort_values(ascending=False)
        .head(10)
    )


def select_country(sales):
    if sales["Country"].dropna().empty:
        return sales

    countries = sorted(sales["Country"].dropna().astype(str).unique())

    selected = choose(
        "Select market scope",
        ["All Countries"] + countries,
        "All Countries"
    )

    if selected == "All Countries":
        return sales

    return sales[sales["Country"] == selected].copy()


def build_basket(sales):
    valid = sales.dropna(subset=["BillNo", "Itemname"]).copy()

    grouped = (
        valid.groupby("BillNo", sort=True)["Itemname"]
        .agg(lambda items: sorted(set(items)))
    )

    transactions = [
        items for items in grouped.tolist()
        if len(items) > 0
    ]

    if not transactions:
        raise ValueError("No valid transactions are available.")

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

    basket.index.name = "BillNo"

    print(f"\nTransactions: {len(basket):,}")
    print(f"Unique products: {basket.shape[1]:,}")

    return transactions, basket


def get_market_basket(sales):
    scoped_sales = select_country(sales)
    transactions, basket = build_basket(scoped_sales)
    return scoped_sales, transactions, basket


def run_eda(sales):
    title("EXPLORATORY DATA ANALYSIS")

    print("\nPrepared sales preview:")
    print(sales.head())

    print("\nSales summary:")
    print(sales[["Quantity", "Price", "Revenue"]].describe().T)

    top_items = (
        sales.groupby("Itemname")
        .agg(
            Units_Sold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Transactions=("BillNo", "nunique")
        )
        .sort_values("Revenue", ascending=False)
        .head(15)
        .reset_index()
    )

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=top_items,
        x="Revenue",
        y="Itemname"
    )
    plt.title("Top 15 Products by Revenue")
    save_figure("top_products_by_revenue.png")

    monthly = (
        sales.dropna(subset=["Date"])
        .assign(Month=lambda x: x["Date"].dt.to_period("M").astype(str))
        .groupby("Month")
        .agg(
            Revenue=("Revenue", "sum"),
            Transactions=("BillNo", "nunique")
        )
        .reset_index()
    )

    if not monthly.empty:
        plt.figure(figsize=(12, 5))
        sns.lineplot(
            data=monthly,
            x="Month",
            y="Revenue",
            marker="o"
        )
        plt.title("Monthly Revenue")
        plt.xticks(rotation=45)
        save_figure("monthly_revenue.png")

        monthly.to_csv(OUTPUT_DIR / "monthly_sales_summary.csv", index=False)

    country_sales = (
        sales.groupby("Country")
        .agg(
            Revenue=("Revenue", "sum"),
            Transactions=("BillNo", "nunique")
        )
        .sort_values("Revenue", ascending=False)
        .head(15)
        .reset_index()
    )

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=country_sales,
        x="Revenue",
        y="Country"
    )
    plt.title("Top 15 Countries by Revenue")
    save_figure("country_revenue.png")

    print("\nTop products:")
    print(top_items.to_string(index=False))

    print("\nTop countries:")
    print(country_sales.to_string(index=False))


def run_product_analysis(sales):
    title("PRODUCT PERFORMANCE ANALYSIS")

    metric = choose(
        "Rank products by",
        ["Units Sold", "Revenue", "Transaction Count"],
        "Revenue"
    )

    grouped = (
        sales.groupby("Itemname")
        .agg(
            Units_Sold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Transactions=("BillNo", "nunique"),
            Average_Unit_Price=("Price", "mean")
        )
        .reset_index()
    )

    metric_column = {
        "Units Sold": "Units_Sold",
        "Revenue": "Revenue",
        "Transaction Count": "Transactions"
    }[metric]

    result = grouped.sort_values(metric_column, ascending=False)
    top_n = ask_int("Number of products to display", 20, 1, len(result))
    result = result.head(top_n)

    result.to_csv(OUTPUT_DIR / "product_performance.csv", index=False)

    print(result.to_string(index=False))

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=result,
        x=metric_column,
        y="Itemname"
    )
    plt.title(f"Top {top_n} Products by {metric}")
    save_figure("product_performance.png")


def mine_itemsets(basket, algorithm=None):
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

    if not itemsets.empty:
        itemsets["length"] = itemsets["itemsets"].apply(len)

    return itemsets, elapsed


def format_itemsets(itemsets):
    result = itemsets.copy()

    result["Items"] = result["itemsets"].apply(
        lambda values: ", ".join(sorted(values))
    )

    return result.drop(columns=["itemsets"])


def run_frequent_itemsets(sales):
    title("FREQUENT ITEMSET MINING")

    _, _, basket = get_market_basket(sales)
    itemsets, elapsed = mine_itemsets(basket)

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

    print(f"Frequent itemsets: {len(result):,}")
    print(f"Execution time: {elapsed:.3f} seconds")
    print("\nTop frequent itemsets:")
    print(result.head(30).to_string(index=False))


def generate_rules(itemsets, transaction_count):
    if itemsets.empty or not itemsets["length"].ge(2).any():
        return pd.DataFrame()

    rules = association_rules(
        itemsets,
        metric="confidence",
        min_threshold=CONFIG["min_confidence"],
        num_itemsets=transaction_count
    )

    if rules.empty:
        return rules

    return rules[rules["lift"] >= CONFIG["min_lift"]].copy()


def format_rules(rules):
    result = rules.copy()

    result["Antecedents"] = result["antecedents"].apply(
        lambda values: ", ".join(sorted(values))
    )

    result["Consequents"] = result["consequents"].apply(
        lambda values: ", ".join(sorted(values))
    )

    columns = [
        "Antecedents",
        "Consequents",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction"
    ]

    return result[columns]


def run_association_rules(sales):
    title("ASSOCIATION RULE MINING")

    _, _, basket = get_market_basket(sales)
    itemsets, elapsed = mine_itemsets(basket)
    rules = generate_rules(itemsets, len(basket))

    if rules.empty:
        print("No rules met the selected thresholds.")
        print("Try lowering minimum support, confidence, or lift.")
        return

    result = format_rules(rules).sort_values(
        ["lift", "confidence", "support"],
        ascending=False
    )

    result.to_csv(OUTPUT_DIR / "association_rules.csv", index=False)

    print(f"Frequent itemset mining time: {elapsed:.3f} seconds")
    print(f"Rules found: {len(result):,}")
    print("\nTop association rules:")
    print(result.head(30).to_string(index=False))

    print("\nMetric interpretation:")
    print("Support: proportion of transactions containing both itemsets.")
    print("Confidence: conditional frequency of the consequent given the antecedent.")
    print("Lift: observed co-occurrence relative to independence.")
    print("Lift above 1 indicates positive association, not causation.")


def compare_algorithms(sales):
    title("APRIORI VS FP-GROWTH")

    _, _, basket = get_market_basket(sales)
    results = []

    for algorithm in ["Apriori", "FP-Growth"]:
        itemsets, elapsed = mine_itemsets(basket, algorithm)

        results.append({
            "Algorithm": algorithm,
            "Frequent Itemsets": len(itemsets),
            "Execution Time (seconds)": elapsed
        })

    result = pd.DataFrame(results)
    result.to_csv(OUTPUT_DIR / "algorithm_comparison.csv", index=False)

    print(result.to_string(index=False))


def run_customer_analysis(sales):
    title("CUSTOMER PURCHASING ANALYSIS")

    data = sales.dropna(subset=["CustomerID"]).copy()

    if data.empty:
        print("No customer identifiers are available.")
        return

    invoice_data = (
        data.groupby(["CustomerID", "BillNo"])
        .agg(
            Invoice_Date=("Date", "max"),
            Revenue=("Revenue", "sum"),
            Units=("Quantity", "sum")
        )
        .reset_index()
    )

    reference_date = invoice_data["Invoice_Date"].max() + pd.Timedelta(days=1)

    summary = (
        invoice_data.groupby("CustomerID")
        .agg(
            Frequency=("BillNo", "nunique"),
            Monetary=("Revenue", "sum"),
            Total_Units=("Units", "sum"),
            Last_Purchase=("Invoice_Date", "max")
        )
        .reset_index()
    )

    summary["Recency_Days"] = (
        reference_date - summary["Last_Purchase"]
    ).dt.days

    summary["Average_Order_Value"] = (
        summary["Monetary"] / summary["Frequency"]
    )

    summary = summary.sort_values(
        ["Monetary", "Frequency"],
        ascending=False
    )

    summary.to_csv(OUTPUT_DIR / "customer_purchase_summary.csv", index=False)

    print(f"Customers analyzed: {len(summary):,}")
    print("\nTop 20 customers by monetary value:")
    print(summary.head(20).to_string(index=False))

    plt.figure(figsize=(9, 5))
    sns.histplot(summary["Frequency"], bins=30)
    plt.title("Customer Purchase Frequency")
    plt.xlabel("Number of Invoices")
    plt.ylabel("Number of Customers")
    save_figure("customer_purchase_frequency.png")

    plt.figure(figsize=(9, 5))
    sns.histplot(summary["Monetary"], bins=30)
    plt.title("Customer Monetary Value")
    plt.xlabel("Total Revenue")
    plt.ylabel("Number of Customers")
    save_figure("customer_monetary_distribution.png")


def export_data(sales):
    title("DATA EXPORT")

    export_type = choose(
        "Select export type",
        [
            "Cleaned Sales Records",
            "Product Performance",
            "Monthly Sales Summary",
            "Customer Purchase Summary"
        ],
        "Cleaned Sales Records"
    )

    if export_type == "Cleaned Sales Records":
        result = sales.copy()
        filename = "retail_sales_cleaned.csv"

    elif export_type == "Product Performance":
        result = (
            sales.groupby("Itemname")
            .agg(
                Units_Sold=("Quantity", "sum"),
                Revenue=("Revenue", "sum"),
                Transactions=("BillNo", "nunique"),
                Average_Unit_Price=("Price", "mean")
            )
            .reset_index()
        )
        filename = "product_performance.csv"

    elif export_type == "Monthly Sales Summary":
        result = (
            sales.dropna(subset=["Date"])
            .assign(Month=lambda x: x["Date"].dt.to_period("M").astype(str))
            .groupby("Month")
            .agg(
                Revenue=("Revenue", "sum"),
                Transactions=("BillNo", "nunique")
            )
            .reset_index()
        )
        filename = "monthly_sales_summary.csv"

    else:
        data = sales.dropna(subset=["CustomerID"])

        if data.empty:
            print("No customer identifiers are available.")
            return

        invoice_data = (
            data.groupby(["CustomerID", "BillNo"])
            .agg(
                Invoice_Date=("Date", "max"),
                Revenue=("Revenue", "sum"),
                Units=("Quantity", "sum")
            )
            .reset_index()
        )

        reference_date = invoice_data["Invoice_Date"].max() + pd.Timedelta(days=1)

        result = (
            invoice_data.groupby("CustomerID")
            .agg(
                Frequency=("BillNo", "nunique"),
                Monetary=("Revenue", "sum"),
                Total_Units=("Units", "sum"),
                Last_Purchase=("Invoice_Date", "max")
            )
            .reset_index()
        )

        result["Recency_Days"] = (
            reference_date - result["Last_Purchase"]
        ).dt.days

        result["Average_Order_Value"] = (
            result["Monetary"] / result["Frequency"]
        )

        filename = "customer_purchase_summary.csv"

    path = PROCESSED_DIR / filename
    result.to_csv(path, index=False)

    print(f"\nExported: {path}")
    print(f"Rows: {len(result):,}")
    print(f"Columns: {result.shape[1]}")


def main():
    title("RETAIL MARKET BASKET ANALYSIS")

    try:
        raw = load_dataset()
    except Exception as error:
        print(f"Dataset loading failed: {error}")
        return

    while True:
        action = choose(
            "Main Menu",
            [
                "Dataset Profiling",
                "Configure Data Cleaning",
                "Configure Market Basket Analysis",
                "Exploratory Data Analysis",
                "Product Performance Analysis",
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
            sales = prepare_sales_data(raw)

            if action == "Dataset Profiling":
                profile_dataset(raw, sales)

            elif action == "Configure Data Cleaning":
                configure_preprocessing()

            elif action == "Configure Market Basket Analysis":
                configure_analysis()

            elif action == "Exploratory Data Analysis":
                run_eda(sales)

            elif action == "Product Performance Analysis":
                run_product_analysis(sales)

            elif action == "Frequent Itemset Mining":
                run_frequent_itemsets(sales)

            elif action == "Association Rule Mining":
                run_association_rules(sales)

            elif action == "Compare Apriori and FP-Growth":
                compare_algorithms(sales)

            elif action == "Customer Purchasing Analysis":
                run_customer_analysis(sales)

            elif action == "Export Data":
                export_data(sales)

            elif action == "Exit":
                print("\nThank you for using Retail Market Basket Analysis.")
                break

        except Exception as error:
            print(f"\nOperation failed: {error}")


if __name__ == "__main__":
    main()
