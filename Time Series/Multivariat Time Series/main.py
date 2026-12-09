"""Multivariate time-series analysis and forecasting with the ETTm1 dataset."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import STL


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
DATA_PATH = RAW_DIR / "ETTm1.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
    "main/ETT-small/ETTm1.csv"
)

FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
LOAD_FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
TARGET = "OT"
SEASONAL_PERIOD = 96  # 96 observations per day at 15-minute frequency.


def create_directories() -> None:
    """Create the folders required by the project."""
    for directory in (RAW_DIR, OUTPUT_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def download_dataset(refresh: bool = False) -> Path:
    """Download ETTm1 from the original ETDataset repository."""
    create_directories()
    if DATA_PATH.exists() and not refresh:
        print(f"Using existing dataset: {DATA_PATH}")
        return DATA_PATH

    temporary_path = DATA_PATH.with_suffix(".csv.download")
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "Python-ETTm1-Time-Series-Project/1.0"},
    )

    print("Downloading ETTm1 from the original ETDataset repository...")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise RuntimeError(f"Dataset download returned HTTP {response.status}.")
            temporary_path.write_bytes(response.read())
        if temporary_path.stat().st_size < 100_000:
            raise RuntimeError("The downloaded file is unexpectedly small; download aborted.")
        temporary_path.replace(DATA_PATH)
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download ETTm1. Check your internet connection or download "
            f"the CSV manually from {DATA_URL} and save it as {DATA_PATH}.\n"
            f"Details: {exc}"
        ) from exc

    print(f"Dataset saved to: {DATA_PATH}")
    return DATA_PATH


def load_dataset(path: Path) -> pd.DataFrame:
    """Load, validate, and lightly clean the source dataset."""
    df = pd.read_csv(path, parse_dates=["date"])
    required_columns = ["date", *FEATURES]
    missing_columns = sorted(set(required_columns).difference(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df = df[required_columns].copy()
    df = df.set_index("date").sort_index()
    df.index.name = "date"

    if df.index.has_duplicates:
        duplicate_count = int(df.index.duplicated().sum())
        raise ValueError(f"Found {duplicate_count} duplicate timestamps. Resolve them before modeling.")

    for column in FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    missing_before = int(df[FEATURES].isna().sum().sum())
    if missing_before:
        # Only short internal gaps are interpolated; unresolved edge/long gaps are removed.
        df[FEATURES] = df[FEATURES].interpolate(
            method="time", limit=4, limit_area="inside"
        )
        df = df.dropna(subset=FEATURES)
        print(f"Missing numeric values before cleaning: {missing_before}")
        print(f"Rows remaining after interpolation/dropna: {len(df):,}")

    if len(df) < 2_000:
        raise ValueError("The dataset contains too few valid rows for this project.")

    return df


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split observations chronologically; no random shuffling is applied."""
    train_end = int(len(df) * train_ratio)
    validation_end = int(len(df) * (train_ratio + validation_ratio))
    train = df.iloc[:train_end].copy()
    validation = df.iloc[train_end:validation_end].copy()
    test = df.iloc[validation_end:].copy()
    return train, validation, test


def save_dataset_summary(df: pd.DataFrame) -> None:
    """Save key dataset metadata and descriptive statistics."""
    summary = pd.DataFrame(
        {
            "item": [
                "rows",
                "variables",
                "start_timestamp",
                "end_timestamp",
                "sampling_frequency",
                "missing_values_after_cleaning",
                "duplicate_timestamps",
            ],
            "value": [
                len(df),
                len(FEATURES),
                str(df.index.min()),
                str(df.index.max()),
                "15 minutes (expected)",
                int(df[FEATURES].isna().sum().sum()),
                int(df.index.duplicated().sum()),
            ],
        }
    )
    summary.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)
    df[FEATURES].describe().T.to_csv(OUTPUT_DIR / "descriptive_statistics.csv")

    expected_index = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    missing_timestamps = len(expected_index.difference(df.index))
    if missing_timestamps:
        print(f"Warning: {missing_timestamps:,} expected 15-minute timestamps are absent.")


def run_stationarity_tests(train: pd.DataFrame) -> pd.DataFrame:
    """Run ADF and KPSS tests on each training variable."""
    rows: list[dict[str, object]] = []
    for column in FEATURES:
        values = train[column].dropna().astype(float)
        try:
            adf_result = adfuller(values, autolag="AIC")
            adf_stat, adf_pvalue = float(adf_result[0]), float(adf_result[1])
        except Exception as exc:  # Keep the report useful if a test cannot be computed.
            adf_stat, adf_pvalue = np.nan, np.nan
            print(f"ADF failed for {column}: {exc}")

        try:
            kpss_result = kpss(values, regression="c", nlags="auto")
            kpss_stat, kpss_pvalue = float(kpss_result[0]), float(kpss_result[1])
        except Exception as exc:
            kpss_stat, kpss_pvalue = np.nan, np.nan
            print(f"KPSS failed for {column}: {exc}")

        rows.append(
            {
                "variable": column,
                "adf_statistic": adf_stat,
                "adf_pvalue": adf_pvalue,
                "kpss_statistic": kpss_stat,
                "kpss_pvalue": kpss_pvalue,
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "stationarity_tests.csv", index=False)
    return results


def save_exploratory_figures(df: pd.DataFrame, train: pd.DataFrame) -> None:
    """Create plots for the target, cross-variable relationships, and daily cycle."""
    hourly_target = df[TARGET].resample("1h").mean()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(hourly_target.index, hourly_target.values, linewidth=0.8)
    ax.set(title="ETTm1 Oil Temperature (Hourly Average)", xlabel="Date", ylabel="Oil Temperature (OT)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "target_history.png", dpi=160)
    plt.close(fig)

    correlation = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlation.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title("Correlation Matrix")
    for row in range(len(FEATURES)):
        for column in range(len(FEATURES)):
            ax.text(column, row, f"{correlation.iloc[row, column]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "correlation_matrix.png", dpi=160)
    plt.close(fig)

    daily_profile = df.groupby(df.index.strftime("%H:%M"))[TARGET].mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily_profile.index, daily_profile.values, linewidth=1.5)
    ax.set(title="Average Oil Temperature by Time of Day", xlabel="Time", ylabel="Mean OT")
    ax.set_xticks(range(0, len(daily_profile), 8))
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "daily_profile.png", dpi=160)
    plt.close(fig)

    decomposition_window = train[TARGET].iloc[-SEASONAL_PERIOD * 60 :]
    if len(decomposition_window) >= 2 * SEASONAL_PERIOD:
        decomposition = STL(decomposition_window, period=SEASONAL_PERIOD, robust=True).fit()
        fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
        components = [
            (decomposition.observed, "Observed"),
            (decomposition.trend, "Trend"),
            (decomposition.seasonal, "Seasonal"),
            (decomposition.resid, "Residual"),
        ]
        for axis, (series, label) in zip(axes, components):
            axis.plot(series.index, series.values, linewidth=0.7)
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
        axes[0].set_title("STL Decomposition of OT (Daily Seasonal Period)")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "stl_decomposition.png", dpi=160)
        plt.close(fig)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray, training: np.ndarray) -> dict[str, float]:
    """Calculate forecast errors, including seasonal MASE."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = actual - predicted
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.mean(np.divide(2.0 * np.abs(error), denominator, out=np.zeros_like(error), where=denominator != 0)) * 100

    training = np.asarray(training, dtype=float)
    if len(training) > SEASONAL_PERIOD:
        scale = np.mean(np.abs(training[SEASONAL_PERIOD:] - training[:-SEASONAL_PERIOD]))
    else:
        scale = np.mean(np.abs(np.diff(training))) if len(training) > 1 else np.nan
    mase = float(np.mean(np.abs(error)) / scale) if scale and np.isfinite(scale) else np.nan

    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "sMAPE_percent": float(smape),
        "MASE": mase,
    }


def seasonal_naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the most recent daily seasonal pattern."""
    if len(history) < SEASONAL_PERIOD:
        return np.repeat(history[-1], horizon)
    pattern = np.asarray(history[-SEASONAL_PERIOD:], dtype=float)
    return np.resize(pattern, horizon)


def fit_var_and_forecast(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    maxlags: int,
) -> tuple[pd.DataFrame, pd.DataFrame, int, object]:
    """Select VAR order on training data, validate, then refit before test forecasting."""
    scaler = StandardScaler()
    train_scaled_values = scaler.fit_transform(train[FEATURES])
    train_scaled = pd.DataFrame(train_scaled_values, index=train.index, columns=FEATURES)

    order_selection = VAR(train_scaled).select_order(maxlags=maxlags, trend="c")
    selected_lag = order_selection.selected_orders.get("aic")
    selected_lag = max(1, int(selected_lag)) if selected_lag is not None else 1
    print(f"Selected VAR lag order by AIC: {selected_lag}")

    validation_model = VAR(train_scaled).fit(selected_lag, trend="c")
    validation_scaled_forecast = validation_model.forecast(
        train_scaled.values[-selected_lag:], steps=horizon
    )
    validation_forecast_values = scaler.inverse_transform(validation_scaled_forecast)
    validation_forecast = pd.DataFrame(
        validation_forecast_values,
        index=validation.index[:horizon],
        columns=FEATURES,
    )

    train_validation = pd.concat([train, validation])
    final_scaler = StandardScaler()
    final_scaled_values = final_scaler.fit_transform(train_validation[FEATURES])
    final_scaled = pd.DataFrame(final_scaled_values, index=train_validation.index, columns=FEATURES)
    final_model = VAR(final_scaled).fit(selected_lag, trend="c")
    test_scaled_forecast = final_model.forecast(
        final_scaled.values[-selected_lag:], steps=horizon
    )
    test_forecast_values = final_scaler.inverse_transform(test_scaled_forecast)
    test_forecast = pd.DataFrame(
        test_forecast_values,
        index=test.index[:horizon],
        columns=FEATURES,
    )
    return validation_forecast, test_forecast, selected_lag, final_model


def save_granger_results(var_model: object) -> None:
    """Test whether each load series Granger-predicts oil temperature in the fitted VAR."""
    rows: list[dict[str, object]] = []
    for feature in LOAD_FEATURES:
        try:
            result = var_model.test_causality(caused=TARGET, causing=[feature], kind="f")
            rows.append(
                {
                    "causing_variable": feature,
                    "caused_variable": TARGET,
                    "test_statistic": float(result.test_statistic),
                    "p_value": float(result.pvalue),
                    "interpretation_at_5_percent": "Reject no-Granger-causality" if result.pvalue < 0.05 else "Do not reject no-Granger-causality",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "causing_variable": feature,
                    "caused_variable": TARGET,
                    "test_statistic": np.nan,
                    "p_value": np.nan,
                    "interpretation_at_5_percent": f"Test unavailable: {exc}",
                }
            )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "granger_causality.csv", index=False)


def evaluate_forecasts(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    validation_var: pd.DataFrame,
    test_var: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Evaluate persistence, daily seasonal-naive, and VAR forecasts."""
    rows: list[dict[str, object]] = []
    for split_name, history, actual_frame, var_frame in (
        ("validation", train, validation, validation_var),
        ("test", pd.concat([train, validation]), test, test_var),
    ):
        actual = actual_frame[TARGET].to_numpy(dtype=float)[:horizon]
        history_target = history[TARGET].to_numpy(dtype=float)
        forecasts = {
            "Naive": np.repeat(history_target[-1], horizon),
            "Seasonal Naive (96)": seasonal_naive_forecast(history_target, horizon),
            "VAR": var_frame[TARGET].to_numpy(dtype=float),
        }
        for model_name, prediction in forecasts.items():
            row = {"split": split_name, "model": model_name}
            row.update(regression_metrics(actual, prediction, history_target))
            rows.append(row)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT_DIR / "forecast_metrics.csv", index=False)
    return metrics


def save_forecast_figure(test: pd.DataFrame, test_forecast: pd.DataFrame, horizon: int) -> None:
    """Plot the first fixed-origin test horizon and its forecasts."""
    actual = test[TARGET].iloc[:horizon]
    history = pd.concat([test[TARGET].iloc[:0]])
    del history  # Keep the plot limited to the evaluation horizon.

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(actual.index, actual.values, label="Actual OT", linewidth=1.5)
    ax.plot(test_forecast.index, test_forecast[TARGET].values, label="VAR", linewidth=1.2)
    ax.set(title=f"ETTm1 Test Forecast — First {horizon} Steps", xlabel="Date", ylabel="Oil Temperature (OT)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "test_forecast.png", dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and forecast the multivariate ETTm1 dataset.")
    parser.add_argument("--refresh", action="store_true", help="Download the source CSV again.")
    parser.add_argument("--horizon", type=int, default=96, help="Forecast horizon; 96 steps equals one day.")
    parser.add_argument("--maxlags", type=int, default=8, help="Maximum VAR lag considered by AIC.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.horizon < 1:
        raise ValueError("--horizon must be at least 1.")
    if not 1 <= args.maxlags <= 24:
        raise ValueError("--maxlags must be between 1 and 24.")

    create_directories()
    dataset_path = download_dataset(refresh=args.refresh)
    df = load_dataset(dataset_path)
    train, validation, test = chronological_split(df)

    if args.horizon > min(len(validation), len(test)):
        raise ValueError(
            f"Forecast horizon {args.horizon} exceeds the validation/test segment length."
        )

    print("\nDataset overview")
    print(f"Rows: {len(df):,} | Variables: {len(FEATURES)}")
    print(f"Period: {df.index.min()} to {df.index.max()}")
    print(f"Train / validation / test: {len(train):,} / {len(validation):,} / {len(test):,}")
    print(f"Forecast horizon: {args.horizon} observations")

    save_dataset_summary(df)
    stationarity = run_stationarity_tests(train)
    save_exploratory_figures(df, train)

    print("\nStationarity test p-values (training segment)")
    print(stationarity[["variable", "adf_pvalue", "kpss_pvalue"]].to_string(index=False))

    validation_var, test_var, selected_lag, fitted_var = fit_var_and_forecast(
        train, validation, test, args.horizon, args.maxlags
    )
    metrics = evaluate_forecasts(
        train, validation, test, validation_var, test_var, args.horizon
    )
    save_granger_results(fitted_var)

    forecast_output = pd.DataFrame(
        {
            "actual_OT": test[TARGET].iloc[: args.horizon].to_numpy(),
            "naive_OT": np.repeat(pd.concat([train, validation])[TARGET].iloc[-1], args.horizon),
            "seasonal_naive_OT": seasonal_naive_forecast(
                pd.concat([train, validation])[TARGET].to_numpy(), args.horizon
            ),
            "VAR_OT": test_var[TARGET].to_numpy(),
        },
        index=test.index[: args.horizon],
    )
    forecast_output.index.name = "date"
    forecast_output.to_csv(OUTPUT_DIR / "test_forecasts.csv")
    save_forecast_figure(test, test_var, args.horizon)

    print("\nForecast metrics")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected VAR lag: {selected_lag}")
    print(f"Outputs saved in: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
