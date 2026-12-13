"""Jena Climate multivariate time-series forecasting project.

Downloads the prepared Jena Climate 2009-2016 CSV, aggregates it to hourly
observations, performs exploratory analysis, and compares baseline and ML
forecasts of air temperature at a configurable lead time.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
ZIP_NAME = "jena_climate_2009_2016.csv.zip"
CSV_NAME = "jena_climate_2009_2016.csv"
DATE_COLUMN = "Date Time"
TARGET_COLUMN = "T (degC)"
RANDOM_STATE = 42

BASE_FEATURE_CANDIDATES = [
    "T (degC)",
    "Tpot (K)",
    "Tdew (degC)",
    "p (mbar)",
    "rh (%)",
    "VPmax (mbar)",
    "VPact (mbar)",
    "VPdef (mbar)",
    "sh (g/kg)",
    "H2OC (mmol/mol)",
    "rho (g/m**3)",
    "wv (m/s)",
    "max. wv (m/s)",
    "wd_sin",
    "wd_cos",
]
LAG_HOURS = [0, 1, 3, 6, 12, 24, 48, 72, 168]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_directories(data_dir: Path, output_dir: Path) -> None:
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)


def download_dataset(data_dir: Path, refresh: bool = False) -> Path:
    raw_dir = data_dir / "raw"
    zip_path = raw_dir / ZIP_NAME
    csv_path = raw_dir / CSV_NAME

    if refresh:
        csv_path.unlink(missing_ok=True)
        zip_path.unlink(missing_ok=True)

    if csv_path.exists() and csv_path.stat().st_size > 0:
        logging.info("Using existing dataset: %s", csv_path)
        return csv_path

    logging.info("Downloading Jena Climate dataset from the public archive...")
    temporary_path = zip_path.with_suffix(zip_path.suffix + ".part")
    try:
        request = urllib.request.Request(
            DATA_URL,
            headers={"User-Agent": "TimeSeriesLearningProject/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as destination:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)
        temporary_path.replace(zip_path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Dataset download failed. Check your internet connection or download "
            f"the archive manually from {DATA_URL} into {raw_dir}."
        ) from exc

    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)
        raise RuntimeError("The downloaded file is not a valid ZIP archive.")

    try:
        with zipfile.ZipFile(zip_path) as archive:
            matching_names = [
                name for name in archive.namelist()
                if Path(name).name.lower() == CSV_NAME.lower()
            ]
            if not matching_names:
                raise RuntimeError(f"ZIP archive does not contain {CSV_NAME}.")
            with archive.open(matching_names[0]) as source, csv_path.open("wb") as target:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(f"Could not extract the dataset archive: {exc}") from exc

    logging.info("Dataset extracted to %s", csv_path)
    return csv_path


def load_and_prepare_data(csv_path: Path, output_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    logging.info("Reading raw ten-minute observations...")
    raw = pd.read_csv(csv_path)
    if DATE_COLUMN not in raw.columns:
        raise ValueError(f"Expected timestamp column {DATE_COLUMN!r} was not found.")
    if TARGET_COLUMN not in raw.columns:
        raise ValueError(f"Expected target column {TARGET_COLUMN!r} was not found.")

    raw[DATE_COLUMN] = pd.to_datetime(
        raw[DATE_COLUMN], format="%d.%m.%Y %H:%M:%S", errors="coerce"
    )
    invalid_timestamps = int(raw[DATE_COLUMN].isna().sum())
    raw = raw.dropna(subset=[DATE_COLUMN]).copy()
    raw = raw.set_index(DATE_COLUMN).sort_index()

    duplicate_timestamps = int(raw.index.duplicated(keep="first").sum())
    raw = raw.loc[~raw.index.duplicated(keep="first")].copy()

    for column in raw.columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    # Negative wind speeds are physically invalid and are treated as missing.
    for wind_column in ("wv (m/s)", "max. wv (m/s)"):
        if wind_column in raw.columns:
            raw.loc[raw[wind_column] < 0, wind_column] = np.nan

    # Wind direction is circular: encode it before averaging into hourly bins.
    if "wd (deg)" in raw.columns:
        radians = np.deg2rad(raw["wd (deg)"] % 360.0)
        raw["wd_sin"] = np.sin(radians)
        raw["wd_cos"] = np.cos(radians)
        raw = raw.drop(columns=["wd (deg)"])

    raw_missing_fraction = raw.isna().mean().rename("missing_fraction")
    raw_missing_fraction.to_csv(output_dir / "raw_missing_fraction.csv", header=True)

    hourly = raw.resample("h").mean()
    missing_before_interpolation = int(hourly.isna().sum().sum())
    # Only short internal gaps are interpolated; longer gaps remain missing.
    hourly = hourly.interpolate(method="time", limit=3, limit_area="inside")
    remaining_missing = int(hourly.isna().sum().sum())
    hourly = hourly.dropna(subset=[TARGET_COLUMN])

    quality = {
        "raw_rows_after_timestamp_validation": int(len(raw)),
        "invalid_timestamps_dropped": invalid_timestamps,
        "duplicate_timestamps_dropped": duplicate_timestamps,
        "raw_start": str(raw.index.min()),
        "raw_end": str(raw.index.max()),
        "hourly_rows": int(len(hourly)),
        "hourly_start": str(hourly.index.min()),
        "hourly_end": str(hourly.index.max()),
        "hourly_missing_cells_before_interpolation": missing_before_interpolation,
        "hourly_missing_cells_after_short_gap_interpolation": remaining_missing,
        "hourly_missing_target_rows_dropped": int(len(raw.resample("h").mean()) - len(hourly)),
        "analysis_frequency": "1 hour",
    }
    logging.info("Prepared %s hourly observations.", f"{len(hourly):,}")
    return hourly, quality


def build_supervised_frame(
    hourly: pd.DataFrame, horizon_hours: int
) -> tuple[pd.DataFrame, list[str], list[str]]:
    base_features = [
        column for column in BASE_FEATURE_CANDIDATES if column in hourly.columns
    ]
    if TARGET_COLUMN not in base_features:
        raise ValueError("Air temperature is not available as a predictor.")
    if len(base_features) < 5:
        raise ValueError("Too few meteorological predictors were found in the CSV.")

    feature_data: dict[str, pd.Series | np.ndarray] = {}
    for column in base_features:
        for lag in LAG_HOURS:
            feature_data[f"{column}_lag_{lag}h"] = hourly[column].shift(lag)

    # Calendar variables are calculated at the forecast origin, never at the target time.
    hour_angle = 2.0 * np.pi * hourly.index.hour / 24.0
    year_fraction = (hourly.index.dayofyear - 1 + hourly.index.hour / 24.0) / 365.2425
    year_angle = 2.0 * np.pi * year_fraction
    feature_data["hour_sin"] = np.sin(hour_angle)
    feature_data["hour_cos"] = np.cos(hour_angle)
    feature_data["annual_sin"] = np.sin(year_angle)
    feature_data["annual_cos"] = np.cos(year_angle)

    # Rolling statistics use values strictly before the forecast origin.
    temperature_history = hourly[TARGET_COLUMN].shift(1)
    for window in (6, 24, 168):
        feature_data[f"temperature_rolling_mean_{window}h"] = (
            temperature_history.rolling(window=window, min_periods=window).mean()
        )
        feature_data[f"temperature_rolling_std_{window}h"] = (
            temperature_history.rolling(window=window, min_periods=window).std()
        )
    features = pd.DataFrame(feature_data, index=hourly.index)

    target = hourly[TARGET_COLUMN].shift(-horizon_hours).rename("actual_temperature")
    persistence = hourly[TARGET_COLUMN].rename("persistence_prediction")
    seasonal_lag = 24 - horizon_hours
    seasonal_naive = hourly[TARGET_COLUMN].shift(seasonal_lag).rename(
        "daily_seasonal_naive_prediction"
    )

    frame = pd.concat([features, target, persistence, seasonal_naive], axis=1)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    feature_columns = list(features.columns)
    baseline_columns = ["persistence_prediction", "daily_seasonal_naive_prediction"]
    return frame, feature_columns, baseline_columns


def chronological_split(
    frame: pd.DataFrame,
    original_index: pd.DatetimeIndex,
    horizon_hours: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    if not (0.50 <= train_fraction <= 0.85):
        raise ValueError("train_fraction must be between 0.50 and 0.85.")
    if not (0.05 <= validation_fraction <= 0.25):
        raise ValueError("validation_fraction must be between 0.05 and 0.25.")
    if train_fraction + validation_fraction >= 0.95:
        raise ValueError("The split must leave at least 5% for testing.")

    train_boundary = original_index[int(len(original_index) * train_fraction)]
    validation_boundary = original_index[
        int(len(original_index) * (train_fraction + validation_fraction))
    ]
    target_times = frame.index + pd.Timedelta(hours=horizon_hours)

    train_mask = target_times < train_boundary
    validation_mask = (target_times >= train_boundary) & (target_times < validation_boundary)
    test_mask = target_times >= validation_boundary

    train = frame.loc[train_mask].copy()
    validation = frame.loc[validation_mask].copy()
    test = frame.loc[test_mask].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("A chronological split is empty; check the dataset and split ratios.")

    boundaries = {
        "training_target_end_exclusive": str(train_boundary),
        "validation_target_end_exclusive": str(validation_boundary),
        "test_target_start_inclusive": str(validation_boundary),
    }
    logging.info(
        "Split sizes — train: %s, validation: %s, test: %s",
        f"{len(train):,}", f"{len(validation):,}", f"{len(test):,}",
    )
    return train, validation, test, boundaries


def make_models(quick: bool = False) -> dict[str, Any]:
    iterations = 60 if quick else 160
    return {
        "Ridge Regression": Pipeline(
            steps=[("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=iterations,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=RANDOM_STATE,
        ),
    }


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(math.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def run_forecasting(
    feature_columns: list[str],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
    horizon_hours: int,
    quick: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    x_train = train[feature_columns]
    y_train = train["actual_temperature"].to_numpy()
    x_validation = validation[feature_columns]
    y_validation = validation["actual_temperature"].to_numpy()
    x_test = test[feature_columns]
    y_test = test["actual_temperature"].to_numpy()

    validation_predictions: dict[str, np.ndarray] = {
        "Persistence": validation["persistence_prediction"].to_numpy(),
        "Daily Seasonal Naive": validation[
            "daily_seasonal_naive_prediction"
        ].to_numpy(),
    }
    models = make_models(quick=quick)
    for name, model in models.items():
        logging.info("Fitting %s on the training period...", name)
        model.fit(x_train, y_train)
        validation_predictions[name] = model.predict(x_validation)

    validation_rows = []
    for name, prediction in validation_predictions.items():
        metric = calculate_metrics(y_validation, prediction)
        validation_rows.append({"model": name, **{f"validation_{k}": v for k, v in metric.items()}})
    validation_metrics = pd.DataFrame(validation_rows).sort_values("validation_RMSE")
    selected_model = str(validation_metrics.iloc[0]["model"])
    logging.info("Selected by validation RMSE: %s", selected_model)

    train_validation = pd.concat([train, validation]).sort_index()
    x_train_validation = train_validation[feature_columns]
    y_train_validation = train_validation["actual_temperature"].to_numpy()

    test_predictions: dict[str, np.ndarray] = {
        "Persistence": test["persistence_prediction"].to_numpy(),
        "Daily Seasonal Naive": test[
            "daily_seasonal_naive_prediction"
        ].to_numpy(),
    }
    fitted_final: dict[str, Any] = {}
    for name, model in make_models(quick=quick).items():
        logging.info("Refitting %s on training + validation periods...", name)
        model.fit(x_train_validation, y_train_validation)
        fitted_final[name] = model
        test_predictions[name] = model.predict(x_test)

    metric_rows = []
    for name, prediction in test_predictions.items():
        validation_metric = validation_metrics.loc[
            validation_metrics["model"] == name
        ].iloc[0].to_dict()
        test_metric = calculate_metrics(y_test, prediction)
        metric_rows.append(
            {
                "model": name,
                "selected_by_validation_rmse": name == selected_model,
                **{k: v for k, v in validation_metric.items() if k != "model"},
                **{f"test_{k}": v for k, v in test_metric.items()},
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("test_RMSE")
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)

    origin_index = test.index
    prediction_frame = pd.DataFrame(
        {
            "forecast_origin": origin_index,
            "target_timestamp": origin_index + pd.Timedelta(hours=horizon_hours),
            "actual_temperature": y_test,
        }
    )
    for name, prediction in test_predictions.items():
        prediction_frame[f"{name.lower().replace(' ', '_')}_prediction"] = prediction
    prediction_frame.to_csv(output_dir / "forecast_predictions.csv", index=False)

    if selected_model in fitted_final:
        joblib.dump(fitted_final[selected_model], output_dir / "best_model.joblib")
        with (output_dir / "feature_columns.json").open("w", encoding="utf-8") as file:
            json.dump(feature_columns, file, indent=2)
    else:
        (output_dir / "best_model.joblib").unlink(missing_ok=True)
        (output_dir / "feature_columns.json").unlink(missing_ok=True)

    return metrics, validation_metrics, selected_model


def save_exploratory_outputs(
    hourly: pd.DataFrame, quality: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    quality_rows = [{"metric": key, "value": value} for key, value in quality.items()]
    pd.DataFrame(quality_rows).to_csv(output_dir / "data_quality_report.csv", index=False)
    hourly.describe().T.to_csv(output_dir / "descriptive_statistics.csv")

    monthly_profile = hourly[TARGET_COLUMN].groupby(hourly.index.month).agg(
        ["mean", "std", "min", "max", "count"]
    )
    monthly_profile.index.name = "month"
    monthly_profile.to_csv(output_dir / "monthly_temperature_profile.csv")

    corr_columns = [
        column for column in BASE_FEATURE_CANDIDATES
        if column in hourly.columns and column not in ("wd_sin", "wd_cos")
    ]
    correlation = hourly[corr_columns].corr()
    correlation.to_csv(output_dir / "correlation_matrix.csv")

    # Long hourly series is reduced to daily means for annual STL and ADF testing.
    daily_temperature = hourly[TARGET_COLUMN].resample("D").mean().dropna()
    adf_result: dict[str, Any]
    try:
        adf = adfuller(daily_temperature.to_numpy(), maxlag=30, autolag="AIC")
        adf_result = {
            "series": "daily_mean_temperature",
            "test_statistic": float(adf[0]),
            "p_value": float(adf[1]),
            "used_lag": int(adf[2]),
            "number_of_observations": int(adf[3]),
            "critical_value_1_percent": float(adf[4]["1%"]),
            "critical_value_5_percent": float(adf[4]["5%"]),
            "critical_value_10_percent": float(adf[4]["10%"]),
        }
    except Exception as exc:  # Keep the rest of the project usable if the diagnostic fails.
        adf_result = {"series": "daily_mean_temperature", "error": str(exc)}
    pd.DataFrame([adf_result]).to_csv(output_dir / "adf_test.csv", index=False)

    stl_summary: dict[str, Any] = {"performed": False}
    if len(daily_temperature) >= 2 * 365:
        try:
            stl_result = STL(daily_temperature, period=365, robust=True).fit()
            stl_frame = pd.DataFrame(
                {
                    "observed": daily_temperature,
                    "trend": stl_result.trend,
                    "seasonal": stl_result.seasonal,
                    "residual": stl_result.resid,
                }
            )
            stl_frame.to_csv(output_dir / "stl_daily_decomposition.csv", index_label="date")
            stl_summary = {"performed": True, "period_days": 365}
        except Exception as exc:
            logging.warning("STL decomposition could not be completed: %s", exc)
            stl_summary = {"performed": False, "error": str(exc)}

    # Plot daily means to keep the long historical series readable.
    fig, ax = plt.subplots(figsize=(13, 4.5))
    daily_temperature.plot(ax=ax, linewidth=0.65)
    ax.set(title="Jena Climate — Daily Mean Air Temperature", xlabel="Date", ylabel="Temperature (°C)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "temperature_history.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(monthly_profile.index, monthly_profile["mean"], marker="o")
    ax.fill_between(
        monthly_profile.index,
        monthly_profile["mean"] - monthly_profile["std"],
        monthly_profile["mean"] + monthly_profile["std"],
        alpha=0.2,
    )
    ax.set(
        title="Mean Temperature by Calendar Month",
        xlabel="Month",
        ylabel="Temperature (°C)",
        xticks=range(1, 13),
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "monthly_temperature_profile.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 8))
    image = ax.imshow(correlation.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr_columns)), corr_columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr_columns)), corr_columns, fontsize=7)
    ax.set_title("Weather Variable Correlation Matrix")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(figures_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    if stl_summary.get("performed") and (output_dir / "stl_daily_decomposition.csv").exists():
        stl_frame = pd.read_csv(output_dir / "stl_daily_decomposition.csv", parse_dates=["date"])
        fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
        for axis, column in zip(axes, ["observed", "trend", "seasonal", "residual"]):
            axis.plot(stl_frame["date"], stl_frame[column], linewidth=0.55)
            axis.set_ylabel(column.capitalize())
            axis.grid(alpha=0.2)
        axes[0].set_title("STL Decomposition of Daily Mean Temperature (Annual Period)")
        axes[-1].set_xlabel("Date")
        fig.tight_layout()
        fig.savefig(figures_dir / "stl_annual_decomposition.png", dpi=150)
        plt.close(fig)

    return {"adf_test": adf_result, "stl": stl_summary}


def save_forecast_plot(
    prediction_path: Path, figures_dir: Path, horizon_hours: int, points: int = 24 * 7
) -> None:
    forecast = pd.read_csv(prediction_path, parse_dates=["forecast_origin"])
    if forecast.empty:
        return
    sample = forecast.head(points)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(sample["forecast_origin"], sample["actual_temperature"], label="Actual", linewidth=1.8)
    for column in forecast.columns:
        if column.endswith("_prediction"):
            ax.plot(sample["forecast_origin"], sample[column], label=column.replace("_prediction", ""), alpha=0.8)
    ax.set(title=f"{horizon_hours}-hour-ahead Temperature Forecast — Test Sample", xlabel="Forecast origin", ylabel="Temperature (°C)")
    ax.legend(ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "forecast_comparison.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jena Climate time-series forecasting.")
    parser.add_argument("--horizon-hours", type=int, default=6, help="Forecast lead time (1–24 hours).")
    parser.add_argument("--refresh", action="store_true", help="Download a fresh copy of the dataset.")
    parser.add_argument("--quick", action="store_true", help="Use fewer boosting iterations for a faster run.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing raw data.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for generated outputs.")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    if not 1 <= args.horizon_hours <= 24:
        logging.error("--horizon-hours must be between 1 and 24.")
        return 2

    ensure_directories(args.data_dir, args.output_dir)
    try:
        csv_path = download_dataset(args.data_dir, refresh=args.refresh)
        hourly, quality = load_and_prepare_data(csv_path, args.output_dir)
        diagnostics = save_exploratory_outputs(hourly, quality, args.output_dir)
        supervised, feature_columns, _ = build_supervised_frame(hourly, args.horizon_hours)
        train, validation, test, boundaries = chronological_split(
            supervised,
            hourly.index,
            horizon_hours=args.horizon_hours,
        )
        metrics, validation_metrics, selected_model = run_forecasting(
            feature_columns,
            train,
            validation,
            test,
            args.output_dir,
            horizon_hours=args.horizon_hours,
            quick=args.quick,
        )

        save_forecast_plot(
            args.output_dir / "forecast_predictions.csv",
            args.output_dir / "figures",
            horizon_hours=args.horizon_hours,
        )

        summary = {
            "dataset": "Jena Climate 2009-2016",
            "source_url": DATA_URL,
            "analysis_frequency": "1 hour",
            "forecast_target": TARGET_COLUMN,
            "forecast_horizon_hours": args.horizon_hours,
            "quality": quality,
            "split_boundaries": boundaries,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "number_of_features": int(len(feature_columns)),
            "selected_model_by_validation_rmse": selected_model,
            "best_test_model_by_rmse": str(metrics.iloc[0]["model"]),
            "diagnostics": diagnostics,
            "quick_mode": bool(args.quick),
        }
        with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, default=str)

        logging.info("Selected model: %s", selected_model)
        logging.info("Test metrics:\n%s", metrics.to_string(index=False))
        logging.info("Outputs written to %s", args.output_dir.resolve())
        return 0
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        logging.error("Project failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
