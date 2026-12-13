"""Deep-learning forecasting experiments on the M4 Hourly dataset.

The script downloads the official M4 Hourly train/test CSV files, trains a
shared global neural forecaster, and evaluates 48-step forecasts against the
public M4 test targets. Each series is normalized using its input context only.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


LOGGER = logging.getLogger("m4_hourly")
HORIZON = 48
SEASONAL_PERIOD = 24
TRAIN_URL = (
    "https://raw.githubusercontent.com/Mcompetitions/M4-methods/"
    "master/Dataset/Train/Hourly-train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/Mcompetitions/M4-methods/"
    "master/Dataset/Test/Hourly-test.csv"
)
MODEL_NAMES = ("gru", "lstm", "transformer", "nbeats")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train global deep-learning models on the M4 Hourly dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--refresh", action="store_true", help="Download the source files again.")
    parser.add_argument(
        "--models", default="gru",
        help="Comma-separated models: gru,lstm,transformer,nbeats. Default: gru.",
    )
    parser.add_argument("--context", type=int, default=168, help="Input history length; default is 168 hours.")
    parser.add_argument("--stride", type=int, default=24, help="Sliding-window stride for training samples.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-series", type=int, default=0, help="Use only the first N series; 0 means all 414.")
    parser.add_argument("--quick", action="store_true", help="Small smoke experiment (not a benchmark run).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot find a CUDA device.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def download_file(url: str, destination: Path, refresh: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        LOGGER.info("Using cached file: %s", destination)
        return

    temp_path = destination.with_suffix(destination.suffix + ".part")
    LOGGER.info("Downloading %s", url)
    try:
        with requests.get(url, stream=True, timeout=(20, 120), headers={"User-Agent": "m4-hourly-research-project/1.0"}) as response:
            response.raise_for_status()
            with temp_path.open("wb") as file_handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        file_handle.write(chunk)
        if temp_path.stat().st_size < 1000:
            raise RuntimeError(f"Downloaded file is unexpectedly small: {temp_path.stat().st_size} bytes")
        temp_path.replace(destination)
    except requests.RequestException as exc:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url}. Check your internet connection or download the CSV manually."
        ) from exc
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def load_wide_m4_csv(path: Path) -> dict[str, np.ndarray]:
    """Load M4 wide CSV: first column is the series ID, remaining cells are values."""
    frame = pd.read_csv(path)
    if frame.empty or frame.shape[1] < 2:
        raise ValueError(f"Unexpected M4 CSV structure in {path}.")

    result: dict[str, np.ndarray] = {}
    id_column = frame.columns[0]
    for _, row in frame.iterrows():
        series_id = str(row[id_column]).strip()
        values = pd.to_numeric(row.iloc[1:], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not series_id or values.size == 0:
            continue
        result[series_id] = values
    if not result:
        raise ValueError(f"No valid time series found in {path}.")
    return result


def load_dataset(data_dir: Path, refresh: bool, max_series: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    train_path = data_dir / "Hourly-train.csv"
    test_path = data_dir / "Hourly-test.csv"
    download_file(TRAIN_URL, train_path, refresh)
    download_file(TEST_URL, test_path, refresh)

    train = load_wide_m4_csv(train_path)
    test = load_wide_m4_csv(test_path)
    common_ids = sorted(set(train).intersection(test), key=lambda x: int(x[1:]) if x[1:].isdigit() else x)
    if len(common_ids) != 414:
        LOGGER.warning("Expected 414 common series; found %d.", len(common_ids))
    if max_series > 0:
        common_ids = common_ids[:max_series]
    train = {key: train[key] for key in common_ids}
    test = {key: test[key] for key in common_ids}

    for series_id in common_ids:
        if len(test[series_id]) != HORIZON:
            raise ValueError(f"{series_id} has {len(test[series_id])} test values; expected {HORIZON}.")
        if len(train[series_id]) <= HORIZON + 24:
            raise ValueError(f"{series_id} has too few training observations: {len(train[series_id])}.")
    return train, test


def save_dataset_summary(train: dict[str, np.ndarray], output_dir: Path) -> None:
    rows = []
    for series_id, values in train.items():
        rows.append({
            "series_id": series_id,
            "train_length": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        })
    pd.DataFrame(rows).to_csv(output_dir / "dataset_summary.csv", index=False)


class WindowDataset(Dataset):
    def __init__(self, windows: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        context, target = self.windows[index]
        mean = float(np.mean(context))
        scale = float(np.std(context))
        if scale < 1e-6:
            scale = 1.0
        x = (context - mean) / scale
        y = (target - mean) / scale
        return torch.from_numpy(x.astype(np.float32)).unsqueeze(-1), torch.from_numpy(y.astype(np.float32))


def create_windows(
    series: Iterable[np.ndarray], context: int, horizon: int, stride: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    windows: list[tuple[np.ndarray, np.ndarray]] = []
    for values in series:
        stop = len(values) - context - horizon + 1
        for start in range(0, max(0, stop), stride):
            x = values[start:start + context]
            y = values[start + context:start + context + horizon]
            if len(x) == context and len(y) == horizon:
                windows.append((x.astype(np.float32), y.astype(np.float32)))
    if not windows:
        raise ValueError("No training windows were generated. Reduce --context or --stride.")
    return windows


def create_validation_windows(
    train: dict[str, np.ndarray], context: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[str]]:
    windows: list[tuple[np.ndarray, np.ndarray]] = []
    ids: list[str] = []
    for series_id, values in train.items():
        history = values[:-HORIZON]
        target = values[-HORIZON:]
        if len(history) < context:
            continue
        windows.append((history[-context:].astype(np.float32), target.astype(np.float32)))
        ids.append(series_id)
    if not windows:
        raise ValueError("No validation windows available; reduce --context.")
    return windows, ids


class RecurrentForecaster(nn.Module):
    def __init__(self, kind: str, context: int, horizon: int, hidden: int) -> None:
        super().__init__()
        recurrent = nn.GRU if kind == "gru" else nn.LSTM
        self.encoder = recurrent(
            input_size=1, hidden_size=hidden, num_layers=2,
            dropout=0.1, batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, state = self.encoder(x)
        hidden = state[0] if isinstance(state, tuple) else state
        return self.head(hidden[-1])


class TransformerForecaster(nn.Module):
    def __init__(self, context: int, horizon: int, hidden: int) -> None:
        super().__init__()
        dimension = hidden if hidden % 4 == 0 else hidden + (4 - hidden % 4)
        self.input_projection = nn.Linear(1, dimension)
        self.position = nn.Parameter(torch.zeros(1, context, dimension))
        layer = nn.TransformerEncoderLayer(
            d_model=dimension, nhead=4, dim_feedforward=dimension * 4,
            dropout=0.1, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dimension)
        self.head = nn.Sequential(nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, horizon))
        nn.init.normal_(self.position, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_projection(x) + self.position[:, :x.shape[1], :]
        z = self.encoder(z)
        return self.head(self.norm(z[:, -1, :]))


class NBeatsBlock(nn.Module):
    def __init__(self, context: int, horizon: int, hidden: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(context, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.backcast = nn.Linear(hidden, context)
        self.forecast = nn.Linear(hidden, horizon)

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.layers(residual)
        return self.backcast(hidden), self.forecast(hidden)


class NBeatsForecaster(nn.Module):
    def __init__(self, context: int, horizon: int, hidden: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([NBeatsBlock(context, horizon, hidden) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x.squeeze(-1)
        forecast = torch.zeros(x.shape[0], HORIZON, device=x.device, dtype=x.dtype)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast


def build_model(name: str, context: int, hidden: int) -> nn.Module:
    if name in ("gru", "lstm"):
        return RecurrentForecaster(name, context, HORIZON, hidden)
    if name == "transformer":
        return TransformerForecaster(context, HORIZON, hidden)
    if name == "nbeats":
        return NBeatsForecaster(context, HORIZON, hidden)
    raise ValueError(f"Unsupported model: {name}")


def batch_to_device(batch: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return x.to(device), y.to(device)


def validation_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x, y = batch_to_device(batch, device)
            prediction = model(x)
            losses.append(float(torch.mean(torch.abs(prediction - y)).item()))
    return float(np.mean(losses))


def fit_model(
    name: str,
    train_windows: list[tuple[np.ndarray, np.ndarray]],
    validation_windows: list[tuple[np.ndarray, np.ndarray]],
    context: int,
    hidden: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, int, list[dict[str, float]]]:
    set_seed(seed)
    model = build_model(name, context, hidden).to(device)
    train_loader = DataLoader(WindowDataset(train_windows), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(WindowDataset(validation_windows), batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.SmoothL1Loss()

    best_loss = math.inf
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            x, y = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = criterion(prediction, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        val_mae = validation_loss(model, val_loader, device)
        scheduler.step(val_mae)
        train_loss = float(np.mean(train_losses))
        history.append({"model": name, "epoch": epoch, "train_loss": train_loss, "validation_mae": val_mae})
        LOGGER.info("%s | epoch %02d/%02d | train loss %.5f | validation MAE %.5f", name, epoch, epochs, train_loss, val_mae)

        if val_mae < best_loss - 1e-5:
            best_loss = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                LOGGER.info("%s early stopping at epoch %d.", name, epoch)
                break

    model.load_state_dict(best_state)
    return model, best_epoch, history


def refit_model(
    name: str,
    windows: list[tuple[np.ndarray, np.ndarray]],
    context: int,
    hidden: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> nn.Module:
    set_seed(seed + 1000)
    model = build_model(name, context, hidden).to(device)
    loader = DataLoader(WindowDataset(windows), batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.SmoothL1Loss()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            x, y = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        LOGGER.info("%s refit | epoch %02d/%02d | loss %.5f", name, epoch, epochs, float(np.mean(losses)))
    return model


def forecast_one(model: nn.Module, history: np.ndarray, context: int, device: torch.device) -> np.ndarray:
    context_values = history[-context:].astype(np.float32)
    mean = float(np.mean(context_values))
    scale = float(np.std(context_values))
    if scale < 1e-6:
        scale = 1.0
    x = (context_values - mean) / scale
    tensor = torch.from_numpy(x).float().view(1, context, 1).to(device)
    model.eval()
    with torch.no_grad():
        normalized_forecast = model(tensor).squeeze(0).cpu().numpy()
    return normalized_forecast * scale + mean


def seasonal_naive(history: np.ndarray) -> np.ndarray:
    daily_pattern = history[-SEASONAL_PERIOD:]
    repeats = int(math.ceil(HORIZON / SEASONAL_PERIOD))
    return np.tile(daily_pattern, repeats)[:HORIZON].astype(float)


def series_metrics(actual: np.ndarray, forecast: np.ndarray, history: np.ndarray) -> dict[str, float]:
    error = forecast - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    smape = float(np.mean(200.0 * np.abs(error) / (np.abs(actual) + np.abs(forecast) + 1e-8)))
    denominator = float(np.mean(np.abs(history[SEASONAL_PERIOD:] - history[:-SEASONAL_PERIOD])))
    mase = mae / max(denominator, 1e-8)
    return {"MAE": mae, "RMSE": rmse, "sMAPE": smape, "MASE": float(mase)}


def evaluate_forecasts(
    train: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    predictions: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    prediction_rows = []
    for model_name, by_series in predictions.items():
        per_series_metrics = []
        for series_id, forecast in by_series.items():
            actual = test[series_id]
            history = train[series_id]
            metrics = series_metrics(actual, forecast, history)
            per_series_metrics.append(metrics)
            for step, (actual_value, predicted_value) in enumerate(zip(actual, forecast), start=1):
                prediction_rows.append({
                    "model": model_name,
                    "series_id": series_id,
                    "horizon_step": step,
                    "actual": float(actual_value),
                    "forecast": float(predicted_value),
                })
        averaged = pd.DataFrame(per_series_metrics).mean()
        metric_rows.append({"model": model_name, "series_count": len(per_series_metrics), **averaged.to_dict()})

    metrics_frame = pd.DataFrame(metric_rows).sort_values("sMAPE").reset_index(drop=True)
    predictions_frame = pd.DataFrame(prediction_rows)
    return metrics_frame, predictions_frame


def save_plots(
    train: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    predictions: dict[str, dict[str, np.ndarray]],
    metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    selected_ids = list(train)[: min(4, len(train))]
    fig, axes = plt.subplots(len(selected_ids), 1, figsize=(12, 3.2 * len(selected_ids)), squeeze=False)
    for axis, series_id in zip(axes[:, 0], selected_ids):
        history = train[series_id]
        axis.plot(np.arange(-min(120, len(history)), 0), history[-120:], label="Training history", linewidth=1.1)
        axis.plot(np.arange(0, HORIZON), test[series_id], label="Actual test", linewidth=1.5)
        for model_name, series_predictions in predictions.items():
            axis.plot(np.arange(0, HORIZON), series_predictions[series_id], label=model_name, alpha=0.85)
        axis.set_title(series_id)
        axis.set_xlabel("Steps relative to forecast origin (hours)")
        axis.set_ylabel("Value")
        axis.grid(alpha=0.25)
        axis.legend(loc="best", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "example_forecasts.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    metrics.set_index("model")[["sMAPE", "MASE"]].plot(kind="bar", ax=axis)
    axis.set_title("M4 Hourly test performance (series-level averages)")
    axis.set_ylabel("Metric value (lower is better)")
    axis.set_xlabel("")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    configure_logging()
    set_seed(args.seed)
    if args.quick:
        args.epochs = min(args.epochs, 3)
        args.patience = min(args.patience, 2)
        args.max_series = args.max_series or 24
        args.stride = max(args.stride, 72)
        args.batch_size = min(args.batch_size, 64)

    if args.context < 48:
        raise ValueError("--context must be at least 48 observations.")
    if args.stride < 1 or args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--stride, --epochs, and --batch-size must be positive.")

    model_names = [name.strip().lower() for name in args.models.split(",") if name.strip()]
    if not model_names or any(name not in MODEL_NAMES for name in model_names):
        raise ValueError(f"--models must contain one or more of: {', '.join(MODEL_NAMES)}")
    if len(set(model_names)) != len(model_names):
        raise ValueError("Duplicate model names were supplied.")

    output_dir = args.output_dir
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    LOGGER.info("Using device: %s", device)

    train, test = load_dataset(args.data_dir, args.refresh, args.max_series)
    LOGGER.info("Loaded %d series. Train lengths: %d–%d; horizon: %d.", len(train), min(map(len, train.values())), max(map(len, train.values())), HORIZON)
    save_dataset_summary(train, output_dir)

    val_windows, _ = create_validation_windows(train, args.context)
    train_for_selection = [values[:-HORIZON] for values in train.values()]
    train_windows = create_windows(train_for_selection, args.context, HORIZON, args.stride)
    full_train_windows = create_windows(train.values(), args.context, HORIZON, args.stride)
    LOGGER.info("Generated %d training windows and %d full-data refit windows.", len(train_windows), len(full_train_windows))

    predictions: dict[str, dict[str, np.ndarray]] = {
        "seasonal_naive_24": {series_id: seasonal_naive(values) for series_id, values in train.items()}
    }
    history_rows: list[dict[str, float]] = []
    best_epochs: dict[str, int] = {}

    for model_name in model_names:
        started = time.time()
        _, best_epoch, history = fit_model(
            model_name, train_windows, val_windows, args.context, args.hidden_size,
            args.epochs, args.patience, args.batch_size, args.learning_rate,
            device, args.seed,
        )
        history_rows.extend(history)
        best_epochs[model_name] = best_epoch
        LOGGER.info("%s selected %d epochs from validation in %.1f seconds.", model_name, best_epoch, time.time() - started)

        final_model = refit_model(
            model_name, full_train_windows, args.context, args.hidden_size,
            best_epoch, args.batch_size, args.learning_rate, device, args.seed,
        )
        model_path = output_dir / "models" / f"{model_name}.pt"
        torch.save({
            "model_name": model_name,
            "model_state_dict": final_model.state_dict(),
            "context_length": args.context,
            "forecast_horizon": HORIZON,
            "hidden_size": args.hidden_size,
            "best_epoch": best_epoch,
        }, model_path)
        predictions[model_name] = {
            series_id: forecast_one(final_model, values, args.context, device)
            for series_id, values in train.items()
        }

    metrics, prediction_frame = evaluate_forecasts(train, test, predictions)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    prediction_frame.to_csv(output_dir / "forecast_predictions.csv", index=False)
    pd.DataFrame(history_rows).to_csv(output_dir / "training_history.csv", index=False)
    save_plots(train, test, predictions, metrics, output_dir)

    summary = {
        "dataset": "M4 Hourly",
        "series_count": len(train),
        "forecast_horizon": HORIZON,
        "context_length": args.context,
        "seasonal_period": SEASONAL_PERIOD,
        "models": model_names,
        "selected_epochs": best_epochs,
        "device": str(device),
        "metrics_are": "unweighted averages of per-series metrics",
        "quick_mode": bool(args.quick),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    LOGGER.info("Experiment completed. Model comparison:\n%s", metrics.to_string(index=False))
    LOGGER.info("Outputs saved to %s", output_dir.resolve())


def main() -> int:
    args = parse_args()
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, requests.RequestException) as exc:
        LOGGER.error("Experiment failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
