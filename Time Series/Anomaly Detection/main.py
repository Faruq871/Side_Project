from __future__ import annotations

import argparse
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler


REPOSITORY = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
FEATURE_COUNT = 38
DEFAULT_MACHINE = "machine-1-1"
LOGGER = logging.getLogger("smd_anomaly_detection")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unsupervised anomaly detection on the Server Machine Dataset (SMD)."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--machine",
        default=DEFAULT_MACHINE,
        help=f"Machine entity to process (default: {DEFAULT_MACHINE}).",
    )
    selection.add_argument(
        "--all-machines",
        action="store_true",
        help="Process all 28 machine entities separately.",
    )
    parser.add_argument("--calibration-fraction", type=float, default=0.30)
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--include-lstm", action="store_true", help="Train an optional PyTorch LSTM autoencoder.")
    parser.add_argument("--window-size", type=int, default=100, help="Sequence length for the LSTM autoencoder.")
    parser.add_argument("--lstm-epochs", type=int, default=5)
    parser.add_argument("--lstm-batch-size", type=int, default=128)
    parser.add_argument("--refresh", action="store_true", help="Download the selected files again.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ServerMachineDataset"))
    return parser.parse_args()


def machine_entities() -> list[str]:
    """Return the 28 entities documented by the original SMD repository."""
    return (
        [f"machine-1-{i}" for i in range(1, 9)]
        + [f"machine-2-{i}" for i in range(1, 10)]
        + [f"machine-3-{i}" for i in range(1, 12)]
    )


def download_file(url: str, destination: Path, refresh: bool = False) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Python SMD research project"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            output.write(response.read())
        if temporary.stat().st_size == 0:
            raise RuntimeError(f"Downloaded file is empty: {url}")
        temporary.replace(destination)
        LOGGER.info("Downloaded %s", destination)
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url}. Check your internet connection or download the file manually."
        ) from exc


def ensure_machine_files(data_dir: Path, machine: str, refresh: bool = False) -> None:
    for split in ("train", "test", "test_label"):
        filename = f"{machine}.txt"
        url = f"{REPOSITORY}/{split}/{filename}"
        download_file(url, data_dir / split / filename, refresh=refresh)


def read_numeric_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    values = pd.read_csv(path, header=None).to_numpy(dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"Expected a non-empty two-dimensional matrix in {path}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values found in {path}; inspect the original file before proceeding.")
    return values


def load_machine(data_dir: Path, machine: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = read_numeric_file(data_dir / "train" / f"{machine}.txt")
    test = read_numeric_file(data_dir / "test" / f"{machine}.txt")
    labels = read_numeric_file(data_dir / "test_label" / f"{machine}.txt").reshape(-1)

    if train.shape[1] != FEATURE_COUNT or test.shape[1] != FEATURE_COUNT:
        raise ValueError(
            f"{machine}: expected {FEATURE_COUNT} variables; got train={train.shape[1]}, "
            f"test={test.shape[1]}. Check that the original SMD files were downloaded."
        )
    if len(test) != len(labels):
        raise ValueError(f"{machine}: test length ({len(test)}) does not match label length ({len(labels)}).")
    unique_labels = set(np.unique(labels).tolist())
    if not unique_labels.issubset({0.0, 1.0}):
        raise ValueError(f"{machine}: expected binary test labels 0/1; found {sorted(unique_labels)}.")
    return train, test, labels.astype(np.int8)


def reconstruction_error(model: PCA, values: np.ndarray) -> np.ndarray:
    transformed = model.transform(values)
    reconstructed = model.inverse_transform(transformed)
    return np.mean(np.square(values - reconstructed), axis=1)


def calculate_metrics(labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    try:
        roc_auc = float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else float("nan")
    except ValueError:
        roc_auc = float("nan")
    try:
        average_precision = float(average_precision_score(labels, scores)) if np.unique(labels).size == 2 else float("nan")
    except ValueError:
        average_precision = float("nan")

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
    }


def plot_series_and_scores(
    machine: str,
    test: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
    figure_dir: Path,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    step = max(1, len(test) // 12000)
    x = np.arange(len(test))[::step]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(x, test[::step, 0], linewidth=0.7, label="Sensor 1")
    anomaly_positions = np.flatnonzero(labels)[::step]
    if anomaly_positions.size:
        ax.scatter(anomaly_positions, test[anomaly_positions, 0], s=8, color="crimson", label="Labeled anomaly")
    ax.set(title=f"{machine}: example sensor and test labels", xlabel="Test time step", ylabel="Sensor value")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(figure_dir / f"{machine}_sensor_and_labels.png", dpi=150)
    plt.close(fig)

    for model_name, model_scores in scores.items():
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(x, model_scores[::step], linewidth=0.7, label="Anomaly score")
        ax.axhline(thresholds[model_name], color="darkorange", linestyle="--", label="Training-calibrated threshold")
        ax.fill_between(x, 0, 1, where=labels[::step].astype(bool), transform=ax.get_xaxis_transform(),
                        color="crimson", alpha=0.12, label="Labeled anomaly")
        ax.set(title=f"{machine}: {model_name} anomaly scores", xlabel="Test time step", ylabel="Anomaly score")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(figure_dir / f"{machine}_{model_name.lower()}_scores.png", dpi=150)
        plt.close(fig)



def make_training_windows(values: np.ndarray, window_size: int, max_windows: int = 5000) -> np.ndarray:
    if len(values) < window_size:
        raise ValueError(f"Need at least {window_size} rows to create LSTM windows.")
    windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=window_size, axis=0)
    windows = windows.transpose(0, 2, 1)
    stride = max(1, int(np.ceil(len(windows) / max_windows)))
    return np.ascontiguousarray(windows[::stride], dtype=np.float32)


def train_lstm_autoencoder(
    fit_values: np.ndarray,
    window_size: int,
    epochs: int,
    batch_size: int,
    model_path: Path,
) -> object:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("The LSTM option requires PyTorch. Install it with: pip install torch") from exc

    class LSTMAutoencoder(nn.Module):
        def __init__(self, n_features: int, hidden_size: int = 32) -> None:
            super().__init__()
            self.encoder = nn.LSTM(n_features, hidden_size, batch_first=True)
            self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            self.output_layer = nn.Linear(hidden_size, n_features)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, (hidden, _) = self.encoder(x)
            repeated = hidden[-1].unsqueeze(1).expand(-1, x.size(1), -1)
            decoded, _ = self.decoder(repeated)
            return self.output_layer(decoded)

    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    windows = make_training_windows(fit_values, window_size)
    dataset = TensorDataset(torch.from_numpy(windows))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    model = LSTMAutoencoder(n_features=fit_values.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        losses: list[float] = []
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        LOGGER.info("LSTM autoencoder epoch %d/%d — loss %.6f", epoch + 1, epochs, float(np.mean(losses)))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_features": fit_values.shape[1],
                "hidden_size": 32, "window_size": window_size}, model_path)
    model.eval()
    return model


def score_lstm_autoencoder(
    model: object,
    prefix: np.ndarray,
    values: np.ndarray,
    window_size: int,
    batch_size: int,
) -> np.ndarray:
    import torch

    if len(prefix) < window_size - 1:
        pad_count = window_size - 1 - len(prefix)
        if len(prefix):
            prefix = np.vstack([np.repeat(prefix[:1], pad_count, axis=0), prefix])
        else:
            prefix = np.repeat(values[:1], window_size - 1, axis=0)
    else:
        prefix = prefix[-(window_size - 1):]

    combined = np.vstack([prefix, values]).astype(np.float32, copy=False)
    windows = np.lib.stride_tricks.sliding_window_view(combined, window_shape=window_size, axis=0)
    windows = windows.transpose(0, 2, 1)
    output_scores: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(windows[start:start + batch_size], dtype=np.float32))
            reconstructed = model(batch)
            errors = torch.mean((reconstructed - batch) ** 2, dim=(1, 2))
            output_scores.append(errors.cpu().numpy())
    return np.concatenate(output_scores)


def process_machine(
    machine: str,
    data_dir: Path,
    output_dir: Path,
    calibration_fraction: float,
    threshold_quantile: float,
    n_estimators: int,
    max_samples: int,
    make_plots: bool,
    include_lstm: bool,
    window_size: int,
    lstm_epochs: int,
    lstm_batch_size: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train, test, labels = load_machine(data_dir, machine)
    calibration_size = max(1, int(round(len(train) * calibration_fraction)))
    fit_end = len(train) - calibration_size
    if fit_end < 100:
        raise ValueError(f"{machine}: not enough training observations after calibration split.")

    fit_raw = train[:fit_end]
    calibration_raw = train[fit_end:]
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    fit_scaled = scaler.fit_transform(fit_raw)
    calibration_scaled = scaler.transform(calibration_raw)
    test_scaled = scaler.transform(test)

    max_samples_fit = min(max_samples, len(fit_scaled))
    forest = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples_fit,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    forest.fit(fit_scaled)
    iforest_calibration_scores = -forest.score_samples(calibration_scaled)
    iforest_test_scores = -forest.score_samples(test_scaled)

    pca = PCA(n_components=0.95, svd_solver="full")
    pca.fit(fit_scaled)
    pca_calibration_scores = reconstruction_error(pca, calibration_scaled)
    pca_test_scores = reconstruction_error(pca, test_scaled)

    score_map = {
        "IsolationForest": (iforest_calibration_scores, iforest_test_scores),
        "PCA": (pca_calibration_scores, pca_test_scores),
    }
    if include_lstm:
        lstm_model = train_lstm_autoencoder(
            fit_scaled, window_size, lstm_epochs, lstm_batch_size,
            output_dir / "models" / f"{machine}_lstm_autoencoder.pt",
        )
        lstm_calibration_scores = score_lstm_autoencoder(
            lstm_model, fit_scaled[-(window_size - 1):], calibration_scaled, window_size, lstm_batch_size
        )
        lstm_test_scores = score_lstm_autoencoder(
            lstm_model, calibration_scaled[-(window_size - 1):], test_scaled, window_size, lstm_batch_size
        )
        score_map["LSTMAutoencoder"] = (lstm_calibration_scores, lstm_test_scores)
    machine_metrics: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    prediction_frame = pd.DataFrame({"time_step": np.arange(len(test)), "label": labels})
    threshold_map: dict[str, float] = {}
    test_score_map: dict[str, np.ndarray] = {}

    quantiles = sorted(set([0.99, 0.995, 0.999, threshold_quantile]))
    for model_name, (calibration_scores, test_scores) in score_map.items():
        threshold = float(np.quantile(calibration_scores, threshold_quantile))
        predictions = (test_scores > threshold).astype(np.int8)
        threshold_map[model_name] = threshold
        test_score_map[model_name] = test_scores
        prediction_frame[f"{model_name.lower()}_score"] = test_scores
        prediction_frame[f"{model_name.lower()}_prediction"] = predictions

        metrics = calculate_metrics(labels, predictions, test_scores)
        machine_metrics.append({
            "machine": machine,
            "model": model_name,
            "threshold_quantile": threshold_quantile,
            "threshold": threshold,
            "n_train": len(train),
            "n_test": len(test),
            "n_features": train.shape[1],
            "n_test_anomalies": int(labels.sum()),
            "pca_components": int(pca.n_components_) if model_name == "PCA" else None,
            **metrics,
        })

        for quantile in quantiles:
            sensitivity_threshold = float(np.quantile(calibration_scores, quantile))
            sensitivity_predictions = (test_scores > sensitivity_threshold).astype(np.int8)
            sensitivity_metrics = calculate_metrics(labels, sensitivity_predictions, test_scores)
            threshold_rows.append({
                "machine": machine,
                "model": model_name,
                "calibration_quantile": quantile,
                "threshold": sensitivity_threshold,
                "precision": sensitivity_metrics["precision"],
                "recall": sensitivity_metrics["recall"],
                "f1": sensitivity_metrics["f1"],
                "false_positive_rate": sensitivity_metrics["false_positive_rate"],
            })

    machine_output = output_dir / "predictions"
    machine_output.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(machine_output / f"{machine}_predictions.csv", index=False)

    if make_plots:
        plot_series_and_scores(machine, test, labels, test_score_map, threshold_map, output_dir / "figures")

    LOGGER.info(
        "%s complete: %d train rows, %d test rows, %d labeled anomalies.",
        machine, len(train), len(test), int(labels.sum())
    )
    return machine_metrics, threshold_rows


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not 0.0 < args.calibration_fraction < 0.8:
        raise ValueError("--calibration-fraction must be greater than 0 and less than 0.8.")
    if not 0.90 < args.threshold_quantile < 1.0:
        raise ValueError("--threshold-quantile must be between 0.90 and 1.0.")
    if args.n_estimators < 10 or args.max_samples < 100:
        raise ValueError("Use at least 10 estimators and 100 max samples.")
    if args.window_size < 5 or args.lstm_epochs < 1 or args.lstm_batch_size < 1:
        raise ValueError("LSTM window size must be at least 5; epochs and batch size must be positive.")

    machines: Iterable[str] = machine_entities() if args.all_machines else [args.machine]
    machines = list(machines)
    valid_machines = set(machine_entities())
    invalid = sorted(set(machines) - valid_machines)
    if invalid:
        raise ValueError(f"Unknown machine identifier(s): {invalid}. Example: {DEFAULT_MACHINE}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: list[dict[str, object]] = []
    all_threshold_rows: list[dict[str, object]] = []

    for machine in machines:
        ensure_machine_files(args.data_dir, machine, refresh=args.refresh)
        metrics, threshold_rows = process_machine(
            machine=machine,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            calibration_fraction=args.calibration_fraction,
            threshold_quantile=args.threshold_quantile,
            n_estimators=args.n_estimators,
            max_samples=args.max_samples,
            make_plots=not args.no_plots,
            include_lstm=args.include_lstm,
            window_size=args.window_size,
            lstm_epochs=args.lstm_epochs,
            lstm_batch_size=args.lstm_batch_size,
        )
        all_metrics.extend(metrics)
        all_threshold_rows.extend(threshold_rows)

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_frame.to_csv(args.output_dir / "model_metrics.csv", index=False)
    pd.DataFrame(all_threshold_rows).to_csv(args.output_dir / "threshold_sensitivity.csv", index=False)

    summary = {
        "dataset": "Server Machine Dataset (SMD)",
        "machines_processed": machines,
        "models": ["IsolationForest", "PCA reconstruction error"] + (["LSTM autoencoder"] if args.include_lstm else []),
        "threshold_quantile": args.threshold_quantile,
        "calibration_fraction": args.calibration_fraction,
        "thresholding": "Quantile estimated from a held-out tail of the normal training split; test labels are not used to set thresholds.",
        "metrics_file": "model_metrics.csv",
        "threshold_sensitivity_file": "threshold_sensitivity.csv",
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Finished. Results saved to %s", args.output_dir.resolve())
    print("\nModel metrics")
    print(metrics_frame[["machine", "model", "precision", "recall", "f1", "roc_auc", "average_precision"]].to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
