"""FRED-MD macroeconomic time-series analysis and factor-augmented forecasting."""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "outputs" / "figures"
OUTPUT_DIR = ROOT / "outputs"
DATA_URL = (
    "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/"
    "fred-md/monthly/current.csv"
)
DATE_COLUMN = "sasdate"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("fred_md")


def make_directories() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def download_dataset(refresh: bool = False) -> Path:
    """Download the current official FRED-MD monthly CSV."""
    make_directories()
    destination = RAW_DIR / "fred_md_current.csv"
    if destination.exists() and not refresh:
        LOGGER.info("Using cached dataset: %s", destination)
        return destination

    LOGGER.info("Downloading the current FRED-MD dataset...")
    response = requests.get(DATA_URL, timeout=90)
    response.raise_for_status()
    if not response.content:
        raise RuntimeError("The FRED-MD download returned an empty file.")
    destination.write_bytes(response.content)
    LOGGER.info("Saved raw dataset to %s", destination)
    return destination


def parse_fred_md(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the official CSV, including its first-row transformation codes."""
    raw = pd.read_csv(path, dtype=str)
    if DATE_COLUMN not in raw.columns:
        raise ValueError(
            f"Expected a '{DATE_COLUMN}' column. The downloaded file may have changed."
        )
    if raw.empty:
        raise ValueError("The downloaded FRED-MD CSV contains no observations.")

    first_value = str(raw.iloc[0][DATE_COLUMN]).strip().lower()
    if first_value.startswith("transform"):
        code_row = raw.iloc[0]
        data = raw.iloc[1:].copy()
    else:
        # Keep the parser usable if the provider later distributes a CSV without
        # the transformation-code row. In that case, raw levels are not transformed.
        LOGGER.warning("No transformation-code row found; treating columns as raw levels.")
        code_row = pd.Series(dtype=object)
        data = raw.copy()

    dates = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    data = data.loc[dates.notna()].copy()
    data.index = pd.DatetimeIndex(dates.loc[dates.notna()], name="date")
    data = data.drop(columns=[DATE_COLUMN])
    data = data.apply(pd.to_numeric, errors="coerce").sort_index()
    data = data.loc[~data.index.duplicated(keep="last")]

    codes: dict[str, float] = {}
    for column in data.columns:
        value = pd.to_numeric(pd.Series([code_row.get(column)]), errors="coerce").iloc[0]
        if pd.notna(value):
            codes[column] = float(value)
    transform_codes = pd.Series(codes, name="transform_code", dtype=float)
    return data, transform_codes


def transform_series(series: pd.Series, code: float | int | None) -> pd.Series:
    """Apply the official FRED-MD transformation code (1 through 7)."""
    if code is None or pd.isna(code):
        return series.copy()
    code = int(code)
    if code == 1:
        return series.copy()
    if code == 2:
        return series.diff()
    if code == 3:
        return series.diff().diff()
    if code == 4:
        return np.log(series.where(series > 0))
    if code == 5:
        return np.log(series.where(series > 0)).diff()
    if code == 6:
        return np.log(series.where(series > 0)).diff().diff()
    if code == 7:
        return series.pct_change(fill_method=None).diff()
    raise ValueError(f"Unsupported FRED-MD transformation code: {code}")


def apply_official_transformations(
    raw_data: pd.DataFrame, transform_codes: pd.Series
) -> pd.DataFrame:
    transformed = pd.DataFrame(index=raw_data.index)
    for column in raw_data.columns:
        code = transform_codes.get(column, np.nan)
        transformed[column] = transform_series(raw_data[column], code)
    return transformed.replace([np.inf, -np.inf], np.nan)


def save_data_profiles(
    raw_data: pd.DataFrame,
    transformed: pd.DataFrame,
    transform_codes: pd.Series,
) -> None:
    metadata = pd.DataFrame({"series": transformed.columns})
    metadata["transform_code"] = metadata["series"].map(transform_codes)
    metadata["raw_missing_pct"] = [raw_data[col].isna().mean() * 100 for col in transformed.columns]
    metadata["transformed_missing_pct"] = [transformed[col].isna().mean() * 100 for col in transformed.columns]
    metadata.to_csv(OUTPUT_DIR / "series_metadata.csv", index=False)

    summary = transformed.describe().T
    summary.insert(0, "missing_pct", transformed.isna().mean() * 100)
    summary.to_csv(OUTPUT_DIR / "transformed_series_summary.csv")
    transform_codes.rename_axis("series").to_csv(OUTPUT_DIR / "transform_codes.csv")
    transformed.to_csv(PROCESSED_DIR / "fred_md_transformed.csv", index_label="date")


def plot_target_series(transformed: pd.DataFrame, target: str) -> None:
    if target not in transformed.columns:
        raise KeyError(f"Target '{target}' is not present in the FRED-MD dataset.")
    fig, ax = plt.subplots(figsize=(12, 5))
    transformed[target].plot(ax=ax, linewidth=1)
    ax.set(title=f"{target}: Officially Transformed Monthly Series", xlabel="Date", ylabel="Transformed value")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "target_series.png", dpi=160)
    plt.close(fig)


def plot_correlation(transformed: pd.DataFrame, target: str) -> None:
    preferred = [target, "CPIAUCSL", "UNRATE", "FEDFUNDS", "PAYEMS", "GS10", "SP500"]
    columns = [column for column in preferred if column in transformed.columns]
    if len(columns) < 2:
        LOGGER.warning("Not enough preferred series are available for a correlation plot.")
        return
    correlation = transformed[columns].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    ax.set_title("Correlation of Officially Transformed Macro Series")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=160)
    plt.close(fig)


def run_stationarity_tests(transformed: pd.DataFrame, target: str) -> None:
    candidates = [target, "CPIAUCSL", "UNRATE", "FEDFUNDS", "PAYEMS", "GS10", "SP500"]
    rows: list[dict[str, object]] = []
    for column in dict.fromkeys(candidates):
        if column not in transformed.columns:
            continue
        values = transformed[column].dropna()
        if len(values) < 30 or values.nunique() < 2:
            continue
        row: dict[str, object] = {"series": column, "observations": len(values)}
        try:
            adf_result = adfuller(values, autolag="AIC")
            row["adf_statistic"] = adf_result[0]
            row["adf_pvalue"] = adf_result[1]
        except Exception as exc:  # noqa: BLE001 - keep the remaining diagnostics running
            row["adf_error"] = str(exc)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kpss_result = kpss(values, regression="c", nlags="auto")
            row["kpss_statistic"] = kpss_result[0]
            row["kpss_pvalue"] = kpss_result[1]
        except Exception as exc:  # noqa: BLE001
            row["kpss_error"] = str(exc)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "stationarity_tests.csv", index=False)


def metric_row(
    horizon: int,
    model_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int | str]:
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.mean(np.divide(2 * np.abs(actual - predicted), denominator,
                              out=np.zeros_like(denominator, dtype=float), where=denominator != 0)) * 100
    return {
        "horizon_months": horizon,
        "model": model_name,
        "observations": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "sMAPE_pct": smape,
        "R2": r2_score(actual, predicted) if len(actual) > 1 else np.nan,
    }


def factor_augmented_forecast(
    transformed: pd.DataFrame,
    target: str = "INDPRO",
    horizons: Iterable[int] = (1, 3, 6, 12),
    test_fraction: float = 0.20,
    n_factors: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate direct h-step factor-augmented regressions against persistence.

    For each horizon, predictors are observed at the forecast origin and the
    dependent variable is the target h months later. Preprocessing and PCA are
    fitted on training origins only. Test origins begin after the chronological
    cutoff, so no future observations enter the model fit.
    """
    if target not in transformed.columns:
        raise KeyError(f"Target '{target}' is not present in the transformed dataset.")
    if not 0.05 <= test_fraction <= 0.40:
        raise ValueError("--test-fraction must be between 0.05 and 0.40.")

    predictors = transformed.drop(columns=[target]).copy()
    predictors = predictors.loc[:, predictors.notna().mean() >= 0.50]
    if predictors.shape[1] == 0:
        raise ValueError("No usable predictor series remain after the missing-data filter.")

    target_values = transformed[target]
    n_observations = len(transformed)
    cutoff = int(n_observations * (1 - test_fraction))
    metric_rows: list[dict[str, float | int | str]] = []
    prediction_frames: list[pd.DataFrame] = []

    for horizon in horizons:
        if horizon < 1:
            raise ValueError("Forecast horizons must be positive integers.")
        origins = np.arange(0, n_observations - horizon)
        targets = origins + horizon
        train_mask = targets < cutoff
        test_mask = origins >= cutoff
        train_origins, train_targets = origins[train_mask], targets[train_mask]
        test_origins, test_targets = origins[test_mask], targets[test_mask]

        train_valid = target_values.iloc[train_origins].notna().to_numpy() & target_values.iloc[train_targets].notna().to_numpy()
        test_valid = target_values.iloc[test_origins].notna().to_numpy() & target_values.iloc[test_targets].notna().to_numpy()
        train_origins, train_targets = train_origins[train_valid], train_targets[train_valid]
        test_origins, test_targets = test_origins[test_valid], test_targets[test_valid]
        if len(train_origins) < 60 or len(test_origins) < 5:
            LOGGER.warning("Skipping %s-month horizon: insufficient train or test observations.", horizon)
            continue

        x_train = predictors.iloc[train_origins].copy()
        x_test = predictors.iloc[test_origins].copy()
        medians = x_train.median()
        usable_columns = medians[medians.notna()].index
        x_train = x_train[usable_columns].fillna(medians[usable_columns])
        x_test = x_test[usable_columns].fillna(medians[usable_columns])
        if x_train.shape[1] == 0:
            LOGGER.warning("Skipping %s-month horizon: no predictors can be imputed.", horizon)
            continue

        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(x_train)
        scaled_test = scaler.transform(x_test)
        factor_count = min(n_factors, scaled_train.shape[1], scaled_train.shape[0] - 1)
        if factor_count < 1:
            LOGGER.warning("Skipping %s-month horizon: insufficient predictors for PCA.", horizon)
            continue
        pca = PCA(n_components=factor_count)
        train_factors = pca.fit_transform(scaled_train)
        test_factors = pca.transform(scaled_test)

        train_target_now = target_values.iloc[train_origins].to_numpy(dtype=float).reshape(-1, 1)
        test_target_now = target_values.iloc[test_origins].to_numpy(dtype=float).reshape(-1, 1)
        train_design = np.column_stack([train_target_now, train_factors])
        test_design = np.column_stack([test_target_now, test_factors])
        y_train = target_values.iloc[train_targets].to_numpy(dtype=float)
        y_test = target_values.iloc[test_targets].to_numpy(dtype=float)

        model = LinearRegression().fit(train_design, y_train)
        factor_prediction = model.predict(test_design)
        persistence_prediction = test_target_now.ravel()

        test_dates = transformed.index[test_targets]
        origin_dates = transformed.index[test_origins]
        prediction_frames.append(pd.DataFrame({
            "origin_date": origin_dates,
            "target_date": test_dates,
            "horizon_months": horizon,
            "actual": y_test,
            "persistence_prediction": persistence_prediction,
            "factor_model_prediction": factor_prediction,
        }))
        metric_rows.append(metric_row(horizon, "Persistence", y_test, persistence_prediction))
        metric_rows.append(metric_row(horizon, "PCA Factor Regression", y_test, factor_prediction))

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    return metrics, predictions


def plot_forecasts(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        return
    for horizon, frame in predictions.groupby("horizon_months"):
        fig, ax = plt.subplots(figsize=(12, 5))
        frame = frame.sort_values("target_date")
        ax.plot(frame["target_date"], frame["actual"], label="Actual", linewidth=1.2)
        ax.plot(frame["target_date"], frame["persistence_prediction"], label="Persistence", alpha=0.8)
        ax.plot(frame["target_date"], frame["factor_model_prediction"], label="PCA factor regression", alpha=0.8)
        ax.set(title=f"INDPRO Direct Forecast Comparison: {horizon}-Month Horizon", xlabel="Target date", ylabel="Transformed INDPRO")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"forecast_{horizon}m.png", dpi=160)
        plt.close(fig)


def run_analysis(args: argparse.Namespace) -> None:
    make_directories()
    raw_path = download_dataset(refresh=args.refresh)
    raw_data, transform_codes = parse_fred_md(raw_path)
    transformed = apply_official_transformations(raw_data, transform_codes)

    if args.start:
        start_date = pd.Timestamp(args.start)
        raw_data = raw_data.loc[raw_data.index >= start_date]
        transformed = transformed.loc[transformed.index >= start_date]

    if args.target not in transformed.columns:
        raise KeyError(
            f"Target '{args.target}' is not available. Check the current FRED-MD columns "
            "or choose another target with --target."
        )

    LOGGER.info("Dataset: %s", raw_path.name)
    LOGGER.info("Observations: %s | Series: %s", len(transformed), transformed.shape[1])
    LOGGER.info("Coverage: %s to %s", transformed.index.min().date(), transformed.index.max().date())

    save_data_profiles(raw_data, transformed, transform_codes)
    plot_target_series(transformed, args.target)
    plot_correlation(transformed, args.target)
    run_stationarity_tests(transformed, args.target)

    metrics, predictions = factor_augmented_forecast(
        transformed,
        target=args.target,
        horizons=args.horizons,
        test_fraction=args.test_fraction,
        n_factors=args.factors,
    )
    metrics.to_csv(OUTPUT_DIR / "forecast_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "forecast_predictions.csv", index=False)
    plot_forecasts(predictions)

    print("\nFRED-MD ANALYSIS COMPLETE")
    print(f"Date range: {transformed.index.min():%Y-%m} to {transformed.index.max():%Y-%m}")
    print(f"Observations: {len(transformed):,} | Series: {transformed.shape[1]:,}")
    print(f"Target: {args.target} (officially transformed series)")
    print(f"Outputs: {OUTPUT_DIR}")
    if not metrics.empty:
        print("\nForecast metrics:")
        print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    else:
        print("No forecast metrics were produced; inspect the dataset and selected options.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze and forecast the FRED-MD monthly macroeconomic panel.")
    parser.add_argument("--refresh", action="store_true", help="Download the latest FRED-MD file again.")
    parser.add_argument("--start", type=str, default=None, help="Optional analysis start date, e.g. 1980-01-01.")
    parser.add_argument("--target", type=str, default="INDPRO", help="FRED-MD series to forecast (default: INDPRO).")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6, 12], help="Forecast horizons in months.")
    parser.add_argument("--test-fraction", type=float, default=0.20, help="Chronological test fraction (0.05 to 0.40).")
    parser.add_argument("--factors", type=int, default=5, help="Number of principal components used as macro factors.")
    return parser


if __name__ == "__main__":
    try:
        run_analysis(build_parser().parse_args())
    except (requests.RequestException, ValueError, KeyError, RuntimeError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
