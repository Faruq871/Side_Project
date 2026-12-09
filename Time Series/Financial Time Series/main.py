from __future__ import annotations

import argparse
import io
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from arch import arch_model
from scipy.stats import kurtosis, skew
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
SERIES_ID = "SP500"
FRED_URL = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={SERIES_ID}"
TRADING_DAYS = 252


def create_directories() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def download_data(refresh: bool = False) -> Path:
    cache_path = RAW_DIR / f"{SERIES_ID}.csv"
    if cache_path.exists() and not refresh:
        print(f"Using cached dataset: {cache_path}")
        return cache_path

    print(f"Downloading {SERIES_ID} from FRED...")
    response = requests.get(FRED_URL, timeout=45, headers={"User-Agent": "python-time-series-project/1.0"})
    response.raise_for_status()
    if not response.text.strip():
        raise RuntimeError("FRED returned an empty response.")
    cache_path.write_bytes(response.content)
    print(f"Saved source data to: {cache_path}")
    return cache_path


def load_data(csv_path: Path, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    if raw.shape[1] < 2:
        raise ValueError("The downloaded CSV does not contain a date column and a value column.")

    date_column = raw.columns[0]
    value_column = SERIES_ID if SERIES_ID in raw.columns else raw.columns[1]
    data = raw[[date_column, value_column]].copy()
    data.columns = ["Date", "Close"]
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data = data.dropna(subset=["Date", "Close"])
    data = data.drop_duplicates(subset="Date").sort_values("Date").set_index("Date")
    data = data.loc[data["Close"] > 0]

    if start:
        data = data.loc[pd.Timestamp(start):]
    if end:
        data = data.loc[:pd.Timestamp(end)]
    if len(data) < 250:
        raise ValueError(
            f"Only {len(data)} observations remain. Select a wider date range; "
            "at least 250 trading observations are required for this analysis."
        )

    data["Simple_Return"] = data["Close"].pct_change() * 100
    data["Log_Return"] = np.log(data["Close"]).diff() * 100
    data["Drawdown"] = data["Close"] / data["Close"].cummax() - 1
    return data.dropna(subset=["Simple_Return", "Log_Return"])


def descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    returns = data["Log_Return"]
    metrics = {
        "Observations": len(data),
        "Start_Date": data.index.min().date().isoformat(),
        "End_Date": data.index.max().date().isoformat(),
        "First_Index_Value": data["Close"].iloc[0],
        "Last_Index_Value": data["Close"].iloc[-1],
        "Mean_Daily_Log_Return_Pct": returns.mean(),
        "Median_Daily_Log_Return_Pct": returns.median(),
        "Daily_Volatility_Pct": returns.std(),
        "Annualized_Volatility_Pct": returns.std() * np.sqrt(TRADING_DAYS),
        "Skewness": skew(returns, bias=False),
        "Excess_Kurtosis": kurtosis(returns, fisher=True, bias=False),
        "Minimum_Daily_Return_Pct": returns.min(),
        "Maximum_Daily_Return_Pct": returns.max(),
        "Historical_VaR_95_Pct": returns.quantile(0.05),
        "Historical_Expected_Shortfall_95_Pct": returns[returns <= returns.quantile(0.05)].mean(),
        "Maximum_Drawdown_Pct": data["Drawdown"].min() * 100,
    }
    return pd.DataFrame({"Metric": list(metrics), "Value": list(metrics.values())})


def stationarity_tests(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    series_map = {"Index_Level": data["Close"], "Log_Return": data["Log_Return"]}
    for name, series in series_map.items():
        adf_stat, adf_pvalue, *_ = adfuller(series, autolag="AIC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_pvalue, *_ = kpss(series, regression="c", nlags="auto")
        rows.extend([
            {"Series": name, "Test": "ADF", "Statistic": adf_stat, "P_Value": adf_pvalue,
             "Null_Hypothesis": "The series has a unit root"},
            {"Series": name, "Test": "KPSS", "Statistic": kpss_stat, "P_Value": kpss_pvalue,
             "Null_Hypothesis": "The series is level-stationary"},
        ])
    return pd.DataFrame(rows)


def diagnostic_tests(returns: pd.Series) -> pd.DataFrame:
    rows = []
    for label, values in (("Returns", returns), ("Squared_Returns", returns.pow(2))):
        result = acorr_ljungbox(values, lags=[10, 20], return_df=True)
        for lag, row in result.iterrows():
            rows.append({"Test": "Ljung-Box", "Series": label, "Lag": int(lag),
                         "Statistic": row["lb_stat"], "P_Value": row["lb_pvalue"]})

    arch_stat, arch_pvalue, _, _ = het_arch(returns, nlags=10)
    rows.append({"Test": "ARCH LM", "Series": "Returns", "Lag": 10,
                 "Statistic": arch_stat, "P_Value": arch_pvalue})
    return pd.DataFrame(rows)


def fit_garch_models(train_returns: pd.Series) -> tuple[pd.DataFrame, object, str]:
    comparison = []
    fitted = {}
    for distribution in ("normal", "t"):
        model = arch_model(train_returns, mean="Constant", vol="GARCH", p=1, q=1,
                           dist=distribution, rescale=False)
        result = model.fit(disp="off", show_warning=False)
        fitted[distribution] = result
        comparison.append({
            "Distribution": distribution,
            "AIC": result.aic,
            "BIC": result.bic,
            "Log_Likelihood": result.loglikelihood,
            "Convergence_Flag": result.convergence_flag,
        })

    comparison_df = pd.DataFrame(comparison).sort_values("BIC").reset_index(drop=True)
    selected_distribution = str(comparison_df.loc[0, "Distribution"])
    return comparison_df, fitted[selected_distribution], selected_distribution


def garch_holdout_forecast(train_result: object, test_returns: pd.Series) -> pd.DataFrame:
    params = train_result.params
    required = ("mu", "omega", "alpha[1]", "beta[1]")
    missing = [name for name in required if name not in params.index]
    if missing:
        raise RuntimeError(f"The fitted GARCH model is missing parameters: {missing}")

    mu = float(params["mu"])
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    previous_residual = float(train_result.resid.dropna().iloc[-1])
    previous_variance = float(train_result.conditional_volatility.dropna().iloc[-1] ** 2)

    forecasts = []
    for date, observed_return in test_returns.items():
        forecast_variance = omega + alpha * previous_residual**2 + beta * previous_variance
        forecast_variance = max(float(forecast_variance), np.finfo(float).eps)
        forecasts.append({
            "Date": date,
            "Actual_Log_Return_Pct": float(observed_return),
            "Actual_Squared_Return_Proxy": float(observed_return**2),
            "GARCH_Forecast_Variance": forecast_variance,
            "GARCH_Forecast_Volatility_Pct": np.sqrt(forecast_variance),
        })
        previous_residual = float(observed_return) - mu
        previous_variance = forecast_variance

    return pd.DataFrame(forecasts).set_index("Date")


def score_variance_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    actual = forecasts["Actual_Squared_Return_Proxy"].to_numpy(dtype=float)
    predicted = forecasts["GARCH_Forecast_Variance"].to_numpy(dtype=float)
    predicted = np.maximum(predicted, np.finfo(float).eps)
    mse = float(np.mean((actual - predicted) ** 2))
    qlike = float(np.mean(np.log(predicted) + actual / predicted))
    return pd.DataFrame([
        {"Metric": "MSE_vs_Squared_Return_Proxy", "Value": mse},
        {"Metric": "QLIKE_vs_Squared_Return_Proxy", "Value": qlike},
    ])


def create_plots(data: pd.DataFrame, forecasts: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(data.index, data["Close"], linewidth=1)
    plt.title("S&P 500 Daily Closing Index")
    plt.xlabel("Date")
    plt.ylabel("Index Points")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "sp500_index.png", dpi=150)
    plt.close()

    plt.figure(figsize=(12, 4))
    plt.plot(data.index, data["Log_Return"], linewidth=0.6)
    plt.axhline(0, linewidth=0.8)
    plt.title("S&P 500 Daily Log Returns")
    plt.xlabel("Date")
    plt.ylabel("Log Return (%)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "daily_log_returns.png", dpi=150)
    plt.close()

    rolling_volatility = data["Log_Return"].rolling(21).std() * np.sqrt(TRADING_DAYS)
    plt.figure(figsize=(12, 4))
    plt.plot(rolling_volatility.index, rolling_volatility, linewidth=1)
    plt.title("21-Trading-Day Rolling Annualized Volatility")
    plt.xlabel("Date")
    plt.ylabel("Annualized Volatility (%)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "rolling_volatility.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.hist(data["Log_Return"], bins=60, density=True)
    plt.title("Distribution of Daily Log Returns")
    plt.xlabel("Log Return (%)")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "return_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(12, 4))
    plt.plot(forecasts.index, forecasts["GARCH_Forecast_Volatility_Pct"], linewidth=0.9)
    plt.title("Out-of-Sample One-Step-Ahead GARCH Conditional Volatility")
    plt.xlabel("Date")
    plt.ylabel("Daily Conditional Volatility (%)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "garch_holdout_volatility.png", dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze daily S&P 500 financial time series from FRED.")
    parser.add_argument("--start", type=str, default=None, help="Optional start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=str, default=None, help="Optional end date (YYYY-MM-DD).")
    parser.add_argument("--refresh", action="store_true", help="Download a fresh copy instead of using the cache.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_directories()

    source_path = download_data(refresh=args.refresh)
    data = load_data(source_path, start=args.start, end=args.end)
    if len(data) < 500:
        raise ValueError("At least 500 return observations are required for the train/holdout GARCH analysis.")

    returns = data["Log_Return"]
    split_index = int(len(data) * 0.80)
    train_returns = returns.iloc[:split_index]
    test_returns = returns.iloc[split_index:]

    print(f"Observations: {len(data):,} | Train: {len(train_returns):,} | Holdout: {len(test_returns):,}")
    print(f"Date range: {data.index.min().date()} to {data.index.max().date()}")

    stats = descriptive_statistics(data)
    stationarity = stationarity_tests(data)
    diagnostics = diagnostic_tests(train_returns)
    garch_comparison, selected_model, selected_distribution = fit_garch_models(train_returns)
    forecasts = garch_holdout_forecast(selected_model, test_returns)
    scores = score_variance_forecasts(forecasts)

    data.to_csv(PROCESSED_DIR / "sp500_returns.csv", index_label="Date")
    stats.to_csv(OUTPUT_DIR / "descriptive_statistics.csv", index=False)
    stationarity.to_csv(OUTPUT_DIR / "stationarity_tests.csv", index=False)
    diagnostics.to_csv(OUTPUT_DIR / "diagnostic_tests.csv", index=False)
    garch_comparison.to_csv(OUTPUT_DIR / "garch_model_comparison.csv", index=False)
    forecasts.to_csv(OUTPUT_DIR / "holdout_volatility_forecasts.csv", index_label="Date")
    scores.to_csv(OUTPUT_DIR / "holdout_metrics.csv", index=False)
    create_plots(data, forecasts)

    print("\nGARCH model comparison:")
    print(garch_comparison.to_string(index=False))
    print(f"\nSelected innovation distribution: {selected_distribution}")
    print("\nHoldout variance forecast scores:")
    print(scores.to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
