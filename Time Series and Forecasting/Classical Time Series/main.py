from __future__ import annotations

import hashlib
import shutil
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

DATASET_URL = (
    "https://zenodo.org/api/records/4656298/files/"
    "m3_monthly_dataset.zip/content"
)
ZIP_PATH = RAW_DIR / "m3_monthly_dataset.zip"
TSF_PATH = RAW_DIR / "m3_monthly_dataset.tsf"
EXPECTED_MD5 = "ea900e819028bcb1da5f302994f0cc7f"
FORECAST_HORIZON = 18
SEASONAL_PERIOD = 12
RANDOM_SEED = 42

MODEL_NAMES = ["Naive", "SeasonalNaive", "Drift", "HoltWinters", "ARIMA(1,1,1)"]


def ensure_directories() -> None:
    """Create folders used for downloaded data and generated results."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset() -> Path:
    """Download and extract the official M3 Monthly TSF file from Zenodo."""
    ensure_directories()

    if TSF_PATH.exists():
        return TSF_PATH

    if ZIP_PATH.exists() and file_md5(ZIP_PATH) != EXPECTED_MD5:
        ZIP_PATH.unlink()

    if not ZIP_PATH.exists():
        print("Downloading the M3 Monthly dataset from Zenodo...")
        request = urllib.request.Request(
            DATASET_URL,
            headers={"User-Agent": "Python-Time-Series-Project/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                with ZIP_PATH.open("wb") as output_file:
                    shutil.copyfileobj(response, output_file)
        except Exception as exc:
            ZIP_PATH.unlink(missing_ok=True)
            raise RuntimeError(
                "Dataset download failed. Check your internet connection or "
                "download the ZIP manually from the Zenodo link in README.md."
            ) from exc

    actual_md5 = file_md5(ZIP_PATH)
    if actual_md5 != EXPECTED_MD5:
        ZIP_PATH.unlink(missing_ok=True)
        raise ValueError(
            "The downloaded ZIP failed its MD5 checksum. "
            "Please download the dataset again from the official Zenodo record."
        )

    try:
        with zipfile.ZipFile(ZIP_PATH) as archive:
            tsf_members = [name for name in archive.namelist() if name.lower().endswith(".tsf")]
            if not tsf_members:
                raise FileNotFoundError("The ZIP archive does not contain a .tsf file.")
            member = tsf_members[0]
            with archive.open(member) as source, TSF_PATH.open("wb") as destination:
                shutil.copyfileobj(source, destination)
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError("The M3 dataset archive could not be extracted.") from exc

    print(f"Dataset saved to: {TSF_PATH}")
    return TSF_PATH


def parse_tsf_file(file_path: Path) -> tuple[dict[str, pd.Series], dict[str, object]]:
    """Read the Monash .tsf format used by the M3 Monthly dataset."""
    metadata: dict[str, object] = {}
    records: dict[str, pd.Series] = {}
    in_data_section = False

    with file_path.open("r", encoding="utf-8", errors="replace") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if line.lower() == "@data":
                in_data_section = True
                continue

            if not in_data_section:
                if line.lower().startswith("@attribute "):
                    metadata.setdefault("attributes", []).append(line[len("@attribute "):].strip())
                elif line.startswith("@"):
                    key, _, value = line[1:].partition(" ")
                    metadata[key.lower()] = value.strip()
                continue

            parts = line.split(":")
            if len(parts) < 3:
                continue

            series_id = parts[0].strip()
            start_text = ":".join(parts[1:-1]).strip()
            values_text = parts[-1].strip()

            date_text = start_text.split()[0] if start_text else "1970-01-01"
            start_date = pd.to_datetime(date_text, errors="coerce")
            if pd.isna(start_date):
                raise ValueError(f"Invalid start date for series {series_id}: {start_text}")
            start_date = pd.Timestamp(start_date.year, start_date.month, 1)

            values = [
                np.nan if value.strip() in {"?", ""} else float(value)
                for value in values_text.split(",")
            ]
            if not values:
                continue

            dates = pd.date_range(start=start_date, periods=len(values), freq="MS")
            records[series_id] = pd.Series(values, index=dates, name=series_id, dtype="float64")

    if not records:
        raise ValueError("No time series were parsed from the .tsf file.")

    return records, metadata


def load_dataset() -> tuple[dict[str, pd.Series], dict[str, object]]:
    file_path = download_dataset()
    records, metadata = parse_tsf_file(file_path)
    return records, metadata


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray, train: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    denominator = np.abs(actual) + np.abs(predicted)
    smape_values = np.divide(
        200.0 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors, dtype=float),
        where=denominator != 0,
    )
    smape = float(np.mean(smape_values))

    if len(train) > SEASONAL_PERIOD:
        scale = float(np.mean(np.abs(train[SEASONAL_PERIOD:] - train[:-SEASONAL_PERIOD])))
    elif len(train) > 1:
        scale = float(np.mean(np.abs(np.diff(train))))
    else:
        scale = np.nan
    mase = float(mae / scale) if scale and np.isfinite(scale) else np.nan

    return {"MAE": mae, "RMSE": rmse, "sMAPE": smape, "MASE": mase}


def forecast_with_model(model_name: str, values: np.ndarray, horizon: int) -> np.ndarray:
    """Fit one forecasting method and return its out-of-sample predictions."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError("Not enough observations to fit a forecasting model.")

    if model_name == "Naive":
        return np.repeat(values[-1], horizon)

    if model_name == "SeasonalNaive":
        if len(values) < SEASONAL_PERIOD:
            raise ValueError("Seasonal Naive requires at least 12 observations.")
        return np.resize(values[-SEASONAL_PERIOD:], horizon)

    if model_name == "Drift":
        slope = (values[-1] - values[0]) / (len(values) - 1)
        return values[-1] + slope * np.arange(1, horizon + 1)

    if model_name == "HoltWinters":
        if len(values) < 2 * SEASONAL_PERIOD:
            raise ValueError("Holt-Winters requires at least 24 observations.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ExponentialSmoothing(
                values,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=SEASONAL_PERIOD,
                initialization_method="estimated",
            ).fit(optimized=True)
        return np.asarray(fitted.forecast(horizon), dtype=float)

    if model_name == "ARIMA(1,1,1)":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ARIMA(
                values,
                order=(1, 1, 1),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
        return np.asarray(fitted.forecast(steps=horizon), dtype=float)

    raise ValueError(f"Unknown model: {model_name}")


def run_adf_test(values: np.ndarray) -> tuple[float, float]:
    clean_values = np.asarray(values, dtype=float)
    clean_values = clean_values[np.isfinite(clean_values)]
    if len(clean_values) < 10 or np.nanstd(clean_values) == 0:
        return np.nan, np.nan
    result = adfuller(clean_values, autolag="AIC")
    return float(result[0]), float(result[1])


def plot_series_analysis(series: pd.Series, series_id: str) -> None:
    values = series.dropna()
    if len(values) < 10:
        print("This series is too short for the selected diagnostic plots.")
        return

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(values.index, values.values, linewidth=1.3)
    axes[0, 0].set_title(f"{series_id}: Monthly observations")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Value")

    rolling_window = min(SEASONAL_PERIOD, max(2, len(values) // 4))
    axes[0, 1].plot(values.index, values.values, alpha=0.45, label="Observed")
    axes[0, 1].plot(
        values.index,
        values.rolling(rolling_window).mean(),
        label=f"{rolling_window}-month rolling mean",
    )
    axes[0, 1].set_title("Rolling mean")
    axes[0, 1].legend()

    acf_lags = min(24, max(1, len(values) // 3))
    plot_acf(values, lags=acf_lags, ax=axes[1, 0])
    pacf_lags = min(24, max(1, len(values) // 3), max(1, len(values) // 2 - 1))
    plot_pacf(values, lags=pacf_lags, ax=axes[1, 1], method="ywm")
    axes[1, 0].set_title("Autocorrelation (ACF)")
    axes[1, 1].set_title("Partial autocorrelation (PACF)")

    figure.tight_layout()
    output_path = FIGURE_DIR / f"{series_id}_diagnostics.png"
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)
    print(f"Diagnostic plot saved to: {output_path}")

    if len(values) >= 2 * SEASONAL_PERIOD:
        try:
            decomposition = STL(values, period=SEASONAL_PERIOD, robust=True).fit()
            figure = decomposition.plot()
            figure.set_size_inches(12, 8)
            figure.suptitle(f"{series_id}: STL decomposition", y=1.02)
            figure.tight_layout()
            output_path = FIGURE_DIR / f"{series_id}_stl_decomposition.png"
            figure.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.show()
            plt.close(figure)
            print(f"STL plot saved to: {output_path}")
        except Exception as exc:
            print(f"STL decomposition could not be calculated: {exc}")


def show_series_details(records: dict[str, pd.Series]) -> None:
    series_id = input("Enter a series ID (for example, T1): ").strip()
    if series_id not in records:
        print("Series ID not found. Check the ID and try again.")
        return

    series = records[series_id]
    values = series.dropna().to_numpy(dtype=float)
    adf_stat, adf_pvalue = run_adf_test(values)

    print(f"\nSeries: {series_id}")
    print(f"Observations: {len(series)}")
    print(f"Start: {series.index.min().date()}")
    print(f"End: {series.index.max().date()}")
    print(f"Missing values: {int(series.isna().sum())}")
    print(f"Mean: {np.nanmean(values):,.4f}")
    print(f"Standard deviation: {np.nanstd(values, ddof=1):,.4f}")
    print(f"Minimum: {np.nanmin(values):,.4f}")
    print(f"Maximum: {np.nanmax(values):,.4f}")
    print(f"ADF statistic: {adf_stat:.4f}")
    print(f"ADF p-value: {adf_pvalue:.4f}")
    if np.isfinite(adf_pvalue):
        conclusion = "stationary" if adf_pvalue < 0.05 else "non-stationary"
        print(f"ADF interpretation at 5% significance: {conclusion}")

    plot_series_analysis(series, series_id)


def show_dataset_overview(records: dict[str, pd.Series], metadata: dict[str, object]) -> None:
    lengths = pd.Series({series_id: len(series) for series_id, series in records.items()})
    missing = sum(int(series.isna().sum()) for series in records.values())

    print("\nM3 MONTHLY DATASET OVERVIEW")
    print("-" * 40)
    print(f"Number of series: {len(records):,}")
    print(f"Total observations: {int(lengths.sum()):,}")
    print(f"Minimum series length: {int(lengths.min())}")
    print(f"Maximum series length: {int(lengths.max())}")
    print(f"Average series length: {lengths.mean():.2f}")
    print(f"Missing observations: {missing:,}")
    print(f"Frequency in source metadata: {metadata.get('frequency', 'not specified')}")
    print(f"Forecast horizon in source metadata: {metadata.get('horizon', FORECAST_HORIZON)}")
    print("\nFirst 10 series:")
    print(lengths.head(10).rename("observations").to_string())

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.hist(lengths.values, bins=25, edgecolor="black")
    axis.set_title("Distribution of M3 Monthly Series Lengths")
    axis.set_xlabel("Number of observations")
    axis.set_ylabel("Number of series")
    figure.tight_layout()
    output_path = FIGURE_DIR / "series_length_distribution.png"
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)
    print(f"Overview plot saved to: {output_path}")


def forecast_selected_series(records: dict[str, pd.Series]) -> None:
    series_id = input("Enter a series ID (for example, T1): ").strip()
    if series_id not in records:
        print("Series ID not found. Check the ID and try again.")
        return

    series = records[series_id].dropna()
    values = series.to_numpy(dtype=float)
    forecasts: list[dict[str, object]] = []
    successful: dict[str, np.ndarray] = {}

    print(f"\nForecasting {series_id} for {FORECAST_HORIZON} months...")
    for model_name in MODEL_NAMES:
        try:
            predictions = forecast_with_model(model_name, values, FORECAST_HORIZON)
            if len(predictions) != FORECAST_HORIZON or not np.all(np.isfinite(predictions)):
                raise ValueError("The model returned invalid forecast values.")
            successful[model_name] = predictions
            forecasts.extend(
                {
                    "series_id": series_id,
                    "model": model_name,
                    "forecast_date": date,
                    "forecast": float(value),
                }
                for date, value in zip(
                    pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=FORECAST_HORIZON, freq="MS"),
                    predictions,
                )
            )
            print(f"{model_name}: completed")
        except Exception as exc:
            print(f"{model_name}: skipped ({exc})")

    if not forecasts:
        print("No model produced a valid forecast.")
        return

    forecast_frame = pd.DataFrame(forecasts)
    output_path = OUTPUT_DIR / f"{series_id}_forecasts.csv"
    forecast_frame.to_csv(output_path, index=False)

    figure, axis = plt.subplots(figsize=(13, 6))
    axis.plot(series.index, values, label="Historical", color="black", linewidth=1.5)
    for model_name, predictions in successful.items():
        future_dates = pd.date_range(
            series.index[-1] + pd.offsets.MonthBegin(1),
            periods=FORECAST_HORIZON,
            freq="MS",
        )
        axis.plot(future_dates, predictions, label=model_name)
    axis.set_title(f"{series_id}: 18-Month Forecast Comparison")
    axis.set_xlabel("Date")
    axis.set_ylabel("Value")
    axis.legend()
    figure.tight_layout()
    figure_path = FIGURE_DIR / f"{series_id}_forecast_comparison.png"
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)

    print(f"Forecast table saved to: {output_path}")
    print(f"Forecast plot saved to: {figure_path}")


def benchmark_models(records: dict[str, pd.Series]) -> None:
    raw_limit = input("Number of series to evaluate [100, or 'all']: ").strip().lower()
    if raw_limit in {"all", "0"}:
        selected_items = list(records.items())
    else:
        try:
            limit = int(raw_limit) if raw_limit else 100
            if limit < 1:
                raise ValueError
        except ValueError:
            print("Please enter a positive integer or 'all'.")
            return
        rng = np.random.default_rng(RANDOM_SEED)
        keys = list(records)
        chosen = rng.choice(keys, size=min(limit, len(keys)), replace=False)
        selected_items = [(key, records[key]) for key in chosen]

    result_rows: list[dict[str, object]] = []
    print(f"\nEvaluating {len(selected_items):,} series using an 18-month holdout...")

    for position, (series_id, series) in enumerate(selected_items, start=1):
        values = series.dropna().to_numpy(dtype=float)
        if len(values) <= FORECAST_HORIZON + 12:
            continue

        train = values[:-FORECAST_HORIZON]
        actual = values[-FORECAST_HORIZON:]

        for model_name in MODEL_NAMES:
            try:
                predicted = forecast_with_model(model_name, train, FORECAST_HORIZON)
                if len(predicted) != len(actual) or not np.all(np.isfinite(predicted)):
                    continue
                metrics = calculate_metrics(actual, predicted, train)
                result_rows.append({"series_id": series_id, "model": model_name, **metrics})
            except Exception:
                continue

        if position % 10 == 0 or position == len(selected_items):
            print(f"Processed {position:,}/{len(selected_items):,} series")

    if not result_rows:
        print("No valid model results were produced.")
        return

    details = pd.DataFrame(result_rows)
    summary = (
        details.groupby("model", as_index=False)
        .agg(
            series_count=("series_id", "nunique"),
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            sMAPE=("sMAPE", "mean"),
            MASE=("MASE", "mean"),
        )
        .sort_values("sMAPE")
    )

    detail_path = OUTPUT_DIR / "benchmark_details.csv"
    summary_path = OUTPUT_DIR / "benchmark_summary.csv"
    details.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nMODEL BENCHMARK SUMMARY")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(summary["model"], summary["sMAPE"])
    axis.set_title("Average sMAPE by Forecasting Model")
    axis.set_xlabel("Model")
    axis.set_ylabel("sMAPE (%) — lower is better")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure_path = FIGURE_DIR / "model_comparison_smape.png"
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)

    print(f"Detailed results saved to: {detail_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Comparison plot saved to: {figure_path}")


def main() -> None:
    print("=" * 58)
    print("CLASSICAL TIME SERIES | M3 MONTHLY DATASET")
    print("=" * 58)

    try:
        records, metadata = load_dataset()
    except Exception as exc:
        print(f"Unable to load the dataset: {exc}")
        return

    print(f"Loaded {len(records):,} monthly time series.")

    while True:
        print("\nMAIN MENU")
        print("[1] Dataset overview")
        print("[2] Explore one time series (statistics, ADF, ACF, PACF, STL)")
        print("[3] Forecast one time series")
        print("[4] Benchmark forecasting models")
        print("[5] Exit")
        choice = input("Select an option: ").strip()

        if choice == "1":
            show_dataset_overview(records, metadata)
        elif choice == "2":
            show_series_details(records)
        elif choice == "3":
            forecast_selected_series(records)
        elif choice == "4":
            benchmark_models(records)
        elif choice == "5":
            print("Exiting the project. Goodbye!")
            break
        else:
            print("Invalid option. Select a number from 1 to 5.")


if __name__ == "__main__":
    main()
