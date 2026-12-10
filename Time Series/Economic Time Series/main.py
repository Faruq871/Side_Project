"""Analyze and forecast German electricity demand with the OPSD time-series data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_FILE = ROOT / "data" / "raw" / "time_series_60min_singleindex.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
DATA_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
TARGET = "DE_load_actual_entsoe_transparency"
OPTIONAL_COLUMNS = [
    "DE_load_forecast_entsoe_transparency",
    "DE_solar_generation_actual",
    "DE_wind_generation_actual",
    "DE_LU_price_day_ahead",
]
LAGS = (1, 2, 3, 24, 48, 168, 336)
ROLLING_WINDOWS = (24, 168)
RANDOM_STATE = 42


def ensure_directories() -> None:
    DEFAULT_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset(destination: Path, refresh: bool = False) -> Path:
    """Download the official OPSD hourly CSV with a temporary-file safeguard."""
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        print(f"Using existing dataset: {destination}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading OPSD dataset from {DATA_URL}")
    try:
        with requests.get(DATA_URL, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            total_bytes = int(response.headers.get("content-length", 0))
            downloaded = 0
            with temporary_path.open("wb") as output_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    output_file.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        percent = downloaded / total_bytes * 100
                        print(
                            f"\rDownloaded {downloaded / 1024**2:.1f} MB "
                            f"({percent:.1f}%)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\rDownloaded {downloaded / 1024**2:.1f} MB",
                            end="",
                            flush=True,
                        )
        if temporary_path.stat().st_size == 0:
            raise RuntimeError("The downloaded file is empty.")
        temporary_path.replace(destination)
        print(f"\nSaved dataset to: {destination}")
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def load_dataset(data_file: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read the timestamp and available Germany-specific variables."""
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset not found: {data_file}")

    header = pd.read_csv(data_file, nrows=0)
    available = set(header.columns)
    if "utc_timestamp" not in available:
        raise ValueError("The source file does not contain the required 'utc_timestamp' field.")
    if TARGET not in available:
        raise ValueError(f"The source file does not contain the required target field: {TARGET}")

    selected_columns = ["utc_timestamp", TARGET]
    selected_columns.extend(column for column in OPTIONAL_COLUMNS if column in available)
    missing_optional = [column for column in OPTIONAL_COLUMNS if column not in available]
    if missing_optional:
        print("Optional fields not found and skipped: " + ", ".join(missing_optional))

    frame = pd.read_csv(data_file, usecols=selected_columns, low_memory=False)
    frame["utc_timestamp"] = pd.to_datetime(frame["utc_timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["utc_timestamp"])
    frame = frame.set_index("utc_timestamp").sort_index()
    frame = frame.apply(pd.to_numeric, errors="coerce")
    duplicate_count = int(frame.index.duplicated(keep="first").sum())
    frame = frame[~frame.index.duplicated(keep="first")]

    if frame.empty:
        raise ValueError("No valid observations were found in the dataset.")

    # Preserve genuine missing observations; do not interpolate the target.
    expected_index = pd.date_range(frame.index.min(), frame.index.max(), freq="h", tz="UTC")
    frame = frame.reindex(expected_index)
    frame.index.name = "utc_timestamp"
    frame.attrs["duplicate_count"] = duplicate_count
    return frame, missing_optional


def save_data_quality_report(frame: pd.DataFrame, duplicate_count: int) -> None:
    report_rows = [
        {"item": "row_count_after_hourly_reindex", "value": len(frame)},
        {"item": "duplicate_timestamps_removed", "value": duplicate_count},
        {"item": "start_utc", "value": str(frame.index.min())},
        {"item": "end_utc", "value": str(frame.index.max())},
        {"item": "frequency", "value": "1 hour"},
    ]
    for column in frame.columns:
        report_rows.append(
            {"item": f"missing_pct__{column}", "value": float(frame[column].isna().mean() * 100)}
        )
    pd.DataFrame(report_rows).to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)


def build_seasonal_profiles(frame: pd.DataFrame) -> pd.DataFrame:
    load = frame[TARGET].dropna()
    profiles = [
        load.groupby(load.index.hour).mean().rename_axis("hour_utc").rename("mean_load_mw").reset_index().assign(profile="hour_of_day"),
        load.groupby(load.index.dayofweek).mean().rename_axis("day_of_week").rename("mean_load_mw").reset_index().assign(profile="day_of_week"),
        load.groupby(load.index.month).mean().rename_axis("month").rename("mean_load_mw").reset_index().assign(profile="month"),
    ]
    result = pd.concat(profiles, ignore_index=True, sort=False)
    result.to_csv(OUTPUT_DIR / "seasonal_profiles.csv", index=False)
    return result


def plot_exploration(frame: pd.DataFrame, profiles: pd.DataFrame) -> None:
    load = frame[TARGET].dropna()
    recent = load.tail(24 * 30)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(recent.index, recent.values, linewidth=0.8)
    ax.set(title="German Electricity Demand — Final 30 Days in Dataset", xlabel="Time (UTC)", ylabel="Load (MW)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "recent_electricity_demand.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    hourly = profiles[profiles["profile"] == "hour_of_day"]
    weekly = profiles[profiles["profile"] == "day_of_week"]
    monthly = profiles[profiles["profile"] == "month"]
    axes[0].plot(hourly["hour_utc"], hourly["mean_load_mw"], marker="o")
    axes[0].set(title="Mean Load by Hour of Day (UTC)", xlabel="Hour", ylabel="Mean load (MW)")
    axes[1].bar(weekly["day_of_week"], weekly["mean_load_mw"])
    axes[1].set(title="Mean Load by Day of Week", xlabel="Day (Monday=0)", ylabel="Mean load (MW)", xticks=range(7))
    axes[2].plot(monthly["month"], monthly["mean_load_mw"], marker="o")
    axes[2].set(title="Mean Load by Calendar Month", xlabel="Month", ylabel="Mean load (MW)", xticks=range(1, 13))
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "seasonal_load_profiles.png", dpi=150)
    plt.close(fig)

    generation_columns = [
        column for column in ("DE_solar_generation_actual", "DE_wind_generation_actual")
        if column in frame.columns
    ]
    if generation_columns:
        comparison = frame[[TARGET] + generation_columns].resample("D").mean()
        fig, ax = plt.subplots(figsize=(13, 5))
        for column in generation_columns:
            ax.plot(comparison.index, comparison[column], linewidth=0.9, label=column.replace("DE_", "").replace("_actual", ""))
        ax.set(title="Daily Average Renewable Generation in Germany", xlabel="Date (UTC)", ylabel="Generation (MW)")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "renewable_generation_context.png", dpi=150)
        plt.close(fig)

        renewable_total = frame[generation_columns].sum(axis=1, min_count=1)
        ratio = (renewable_total / frame[TARGET].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        ratio_daily = ratio.resample("D").mean().dropna()
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(ratio_daily.index, ratio_daily.values, linewidth=0.9)
        ax.set(
            title="Wind-and-Solar Generation / Electricity Load (Descriptive Proxy)",
            xlabel="Date (UTC)",
            ylabel="Ratio",
        )
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "wind_solar_to_load_ratio.png", dpi=150)
        plt.close(fig)


def make_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Create leakage-aware one-step-ahead features from past load and time."""
    load = frame[TARGET].astype(float)
    features = pd.DataFrame(index=frame.index)

    for lag in LAGS:
        features[f"load_lag_{lag}"] = load.shift(lag)
    shifted_load = load.shift(1)
    for window in ROLLING_WINDOWS:
        features[f"load_rolling_mean_{window}"] = shifted_load.rolling(window=window, min_periods=window).mean()
        features[f"load_rolling_std_{window}"] = shifted_load.rolling(window=window, min_periods=window).std()

    hour = frame.index.hour
    weekday = frame.index.dayofweek
    day_of_year = frame.index.dayofyear
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    features["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    features["is_weekend"] = (weekday >= 5).astype(int)

    return features, load.rename("actual_load_mw")


def smape(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    denominator = np.abs(actual) + np.abs(predicted)
    values = np.divide(2 * np.abs(predicted - actual), denominator, out=np.zeros_like(denominator), where=denominator != 0)
    return float(np.mean(values) * 100)


def calculate_metrics(y_true: pd.Series, y_pred: pd.Series, mase_scale: float) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "sMAPE_pct": smape(y_true, y_pred),
        "MASE": mae / mase_scale if mase_scale > 0 else np.nan,
    }


def evaluate_models(frame: pd.DataFrame, test_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    features, target = make_features(frame)
    valid = features.notna().all(axis=1) & target.notna()
    features = features.loc[valid]
    target = target.loc[valid]

    if len(target) < 24 * (test_days + 15):
        raise ValueError(
            "Not enough complete hourly observations for the requested test period. "
            "Reduce --test-days or verify the dataset's coverage."
        )

    split_time = frame.index.max() - pd.Timedelta(days=test_days) + pd.Timedelta(hours=1)
    train_mask = features.index < split_time
    test_mask = features.index >= split_time
    X_train, X_test = features.loc[train_mask], features.loc[test_mask]
    y_train, y_test = target.loc[train_mask], target.loc[test_mask]

    if X_train.empty or X_test.empty:
        raise ValueError("The chronological train/test split produced an empty partition.")

    raw_training_load = frame.loc[frame.index < split_time, TARGET].astype(float)
    mase_scale = float((raw_training_load - raw_training_load.shift(168)).abs().dropna().mean())
    if not np.isfinite(mase_scale) or mase_scale == 0:
        raise ValueError("Could not calculate a valid MASE scaling factor.")

    predictions: dict[str, pd.Series] = {
        "Seasonal Naive (24h)": frame[TARGET].shift(24).reindex(y_test.index),
        "Seasonal Naive (168h)": frame[TARGET].shift(168).reindex(y_test.index),
    }

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(X_train, y_train)
    predictions["Ridge Regression"] = pd.Series(ridge.predict(X_test), index=y_test.index)

    gradient_boosting = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )
    gradient_boosting.fit(X_train, y_train)
    predictions["HistGradientBoosting"] = pd.Series(gradient_boosting.predict(X_test), index=y_test.index)

    metric_rows = []
    forecast = pd.DataFrame({"actual_load_mw": y_test})
    for model_name, predicted in predictions.items():
        aligned = pd.concat([y_test.rename("actual"), predicted.rename("predicted")], axis=1).dropna()
        forecast[model_name] = predicted
        metrics = calculate_metrics(aligned["actual"], aligned["predicted"], mase_scale)
        metric_rows.append({"model": model_name, **metrics, "test_observations": len(aligned)})

    metrics_frame = pd.DataFrame(metric_rows).sort_values("MAE_MW").reset_index(drop=True)
    forecast.to_csv(OUTPUT_DIR / "forecast_results.csv", index_label="utc_timestamp")
    metrics_frame.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    return metrics_frame, forecast


def plot_forecasts(forecast: pd.DataFrame) -> None:
    if forecast.empty:
        return
    plot_frame = forecast.tail(min(len(forecast), 24 * 7))
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(plot_frame.index, plot_frame["actual_load_mw"], label="Actual", linewidth=1.8)
    for column in ("Seasonal Naive (24h)", "Seasonal Naive (168h)", "Ridge Regression", "HistGradientBoosting"):
        if column in plot_frame:
            ax.plot(plot_frame.index, plot_frame[column], label=column, linewidth=1.0, alpha=0.85)
    ax.set(title="Hourly Electricity Demand: One-Step-Ahead Predictions", xlabel="Time (UTC)", ylabel="Load (MW)")
    ax.legend(ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "forecast_comparison.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and forecast German electricity demand using OPSD data.")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE, help="Path to a local OPSD hourly CSV file.")
    parser.add_argument("--test-days", type=int, default=30, help="Number of final calendar days in the chronological test period (default: 30).")
    parser.add_argument("--refresh", action="store_true", help="Download a fresh copy of the official source CSV.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.test_days < 1:
        print("Error: --test-days must be at least 1.", file=sys.stderr)
        return 2

    ensure_directories()
    try:
        if args.data_file.resolve() == DEFAULT_DATA_FILE.resolve():
            data_file = download_dataset(args.data_file, refresh=args.refresh)
        else:
            data_file = args.data_file
            if not data_file.exists():
                raise FileNotFoundError(f"Local dataset does not exist: {data_file}")

        frame, missing_optional = load_dataset(data_file)
        duplicate_count = int(frame.attrs.get("duplicate_count", 0))
        save_data_quality_report(frame, duplicate_count)
        profiles = build_seasonal_profiles(frame)
        plot_exploration(frame, profiles)
        metrics, forecast = evaluate_models(frame, test_days=args.test_days)
        plot_forecasts(forecast)

        print("\nDataset summary")
        print("---------------")
        print(f"Observations: {len(frame):,}")
        print(f"Period (UTC): {frame.index.min()} to {frame.index.max()}")
        print(f"Target missing: {frame[TARGET].isna().mean():.2%}")
        if missing_optional:
            print("Optional columns skipped: " + ", ".join(missing_optional))
        print("\nHoldout metrics (rolling one-step-ahead)")
        print("---------------------------------------")
        print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
        print(f"\nOutputs saved to: {OUTPUT_DIR}")
        return 0
    except (requests.RequestException, FileNotFoundError, ValueError, RuntimeError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
