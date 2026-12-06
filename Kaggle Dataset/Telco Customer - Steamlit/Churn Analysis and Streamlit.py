# Generated from: DMW_W13_Churn Analysis and Streamlit.ipynb
# Converted at: 2026-11-28T10:01:02.107Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt

FILE = "C:\Statistika\Semester 5\Datmin\Dataset W13_archive\WA_Fn-UseC_-Telco-Customer-Churn.csv"

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # TotalCharges is read as object because some values are blank (" ")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = df["TotalCharges"].isna().sum()
    print(f"[INFO] TotalCharges blank: {n_blank} row (tenure=0) -> filled 0.0")
    # Note: filling with 0 is an ASSUMPTION (new customers, no accumulated bill yet).
    # Alternatives: fill with MonthlyCharges, or drop those rows entirely.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Numeric target column for rate and correlation calculations
    df["ChurnFlag"] = df["Churn"].eq("Yes").astype(int)

    # Tenure groups (in months)
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )
    return df

def churn_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return customer count, churn count, and churn rate (%) per category."""
    out = (
        df.groupby(col, observed=True)
          .agg(Sum=("ChurnFlag", "size"),
               Churn=("ChurnFlag", "sum"),
               ChurnRate=("ChurnFlag", "mean"))
          .sort_values("ChurnRate", ascending=False)
    )
    out["ChurnRate"] = (out["ChurnRate"] * 100).round(2)
    return out

def main():
    df = load_and_clean(FILE)

    print("Dimensi:", df.shape)
    print("\nMissing per columns:\n", df.isna().sum())
    print(f"Churn rate: {df['ChurnFlag'].mean()*100:.2f}% "
          f"({df['ChurnFlag'].sum()} dari {len(df)} pelanggan)")
    print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))

    # customerID is intentionally excluded: it is an identifier, not a feature
    kategori = ["Contract", "InternetService", "PaymentMethod",
                "OnlineSecurity", "TechSupport", "PaperlessBilling",
                "SeniorCitizen", "gender", "TenureGroup"]
    for col in kategori:
        print(f"\n CHURN BASED on {col.upper()} ")
        print(churn_by(df, col))

    print("\nPearson")
    num = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]]
    print(num.corr().round(3))

    print("\nAverage Churn Type")
    print(df.groupby("Churn")[["MonthlyCharges", "TotalCharges", "tenure"]].mean().round(2))

    # --- Summary visualizations ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    churn_by(df, "Contract")["ChurnRate"].plot.bar(ax=axes[0, 0], title="Churn % per Contract")
    churn_by(df, "InternetService")["ChurnRate"].plot.bar(ax=axes[0, 1], title="Churn % per Internet Service")
    for label, sub in df.groupby("Churn"):
        axes[1, 0].hist(sub["tenure"], bins=24, alpha=0.6, label=f"Churn={label}")
    axes[1, 0].set_title("Distribusi Tenure")
    axes[1, 0].legend()
    df.boxplot(column="MonthlyCharges", by="Churn", ax=axes[1, 1])
    plt.suptitle("")
    axes[1, 1].set_title("MonthlyCharges per Churn")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
