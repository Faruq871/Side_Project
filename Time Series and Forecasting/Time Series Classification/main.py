"""FordA time-series classification benchmark.

Downloads the official FordA train/test .ts files from Zenodo, performs
exploratory analysis, compares classical baselines with MiniRocket, selects a
model on a validation split of the training data, and evaluates it once on the
official test set.
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ZENODO_RECORD_ID = "11191164"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
FILES = ("FordA_TRAIN.ts", "FordA_TEST.ts")
RANDOM_STATE = 42


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_directories(data_dir: Path, output_dir: Path) -> None:
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)


def read_url(url: str, destination: Path, timeout: int = 90) -> None:
    """Download a URL safely through a temporary file."""
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "TimeSeriesLearningProject/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with temporary_path.open("wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
        if temporary_path.stat().st_size == 0:
            raise RuntimeError(f"The server returned an empty file for {url}.")
        temporary_path.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc


def get_zenodo_download_urls() -> dict[str, str]:
    request = urllib.request.Request(
        ZENODO_API_URL,
        headers={"User-Agent": "TimeSeriesLearningProject/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            record = json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Could not read the Zenodo record API. Check your internet connection "
            f"or download the files manually from https://zenodo.org/records/{ZENODO_RECORD_ID}."
        ) from exc

    urls: dict[str, str] = {}
    for item in record.get("files", []):
        key = item.get("key") or item.get("filename")
        links = item.get("links") or {}
        if key in FILES:
            urls[key] = links.get("content") or links.get("download") or links.get("self")
    missing = [name for name in FILES if name not in urls or not urls[name]]
    if missing:
        raise RuntimeError(
            "The Zenodo record did not expose the expected files: " + ", ".join(missing)
        )
    return urls


def download_dataset(data_dir: Path, refresh: bool = False) -> tuple[Path, Path]:
    raw_dir = data_dir / "raw"
    paths = tuple(raw_dir / name for name in FILES)
    if refresh:
        for path in paths:
            path.unlink(missing_ok=True)

    if all(path.exists() and path.stat().st_size > 0 for path in paths):
        logging.info("Using existing FordA files in %s", raw_dir)
        return paths  # type: ignore[return-value]

    logging.info("Retrieving download links from Zenodo record %s", ZENODO_RECORD_ID)
    urls = get_zenodo_download_urls()
    for name, path in zip(FILES, paths):
        if not path.exists() or path.stat().st_size == 0:
            logging.info("Downloading %s", name)
            read_url(urls[name], path)
    return paths  # type: ignore[return-value]


def parse_ts_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the univariate, equal-length FordA .ts format without extra parsers."""
    in_data = False
    series: list[list[float]] = []
    labels: list[str] = []

    with path.open("r", encoding="utf-8-sig") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower() == "@data":
                    in_data = True
                continue

            if ":" not in line:
                raise ValueError(
                    f"Unexpected data row in {path.name} at line {line_number}: "
                    "expected comma-separated values followed by ':' and a class label."
                )
            values_text, label_text = line.rsplit(":", maxsplit=1)
            values = [value.strip() for value in values_text.split(",") if value.strip()]
            if not values:
                raise ValueError(f"Empty time series in {path.name} at line {line_number}.")
            try:
                row = [float(value) for value in values]
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric time-series value in {path.name} at line {line_number}."
                ) from exc
            if not np.isfinite(row).all():
                raise ValueError(f"Non-finite value in {path.name} at line {line_number}.")
            label = label_text.strip()
            if not label:
                raise ValueError(f"Missing class label in {path.name} at line {line_number}.")
            series.append(row)
            labels.append(label)

    if not in_data or not series:
        raise ValueError(f"No @data records were found in {path}.")
    lengths = {len(row) for row in series}
    if len(lengths) != 1:
        raise ValueError(f"Unequal series lengths found in {path.name}: {sorted(lengths)}")
    return np.asarray(series, dtype=np.float32), np.asarray(labels, dtype=str)


def load_dataset(train_path: Path, test_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logging.info("Parsing FordA .ts files...")
    x_train, y_train = parse_ts_file(train_path)
    x_test, y_test = parse_ts_file(test_path)
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Training and test series lengths do not match.")
    if set(np.unique(y_train)) != set(np.unique(y_test)):
        raise ValueError("Training and test files do not contain the same class labels.")
    return x_train, y_train, x_test, y_test


def extract_handcrafted_features(x: np.ndarray) -> np.ndarray:
    """Extract compact distribution, shape, and change features per series."""
    features: list[list[float]] = []
    for row in x:
        diff = np.diff(row)
        split = len(row) // 2
        q10, q25, q50, q75, q90 = np.quantile(row, [0.10, 0.25, 0.50, 0.75, 0.90])
        centered = row - row.mean()
        std = float(row.std())
        skew = float(np.mean(centered**3) / (std**3 + 1e-12))
        kurtosis = float(np.mean(centered**4) / (std**4 + 1e-12) - 3.0)
        crossings = np.mean((row[:-1] >= 0) != (row[1:] >= 0))
        features.append(
            [
                float(row.mean()), std, float(row.min()), float(row.max()),
                float(q10), float(q25), float(q50), float(q75), float(q90),
                skew, kurtosis, float(np.sqrt(np.mean(row**2))),
                float(np.mean(np.abs(row))), float(np.mean(np.abs(diff))),
                float(np.std(diff)), float(np.mean(diff)), float(np.max(np.abs(diff))),
                float(np.mean(row[:split])), float(np.mean(row[split:])),
                float(np.std(row[:split])), float(np.std(row[split:])),
                float(np.mean(np.abs(row[:split]))), float(np.mean(np.abs(row[split:]))),
                float(crossings),
            ]
        )
    return np.asarray(features, dtype=np.float32)


def build_models(args: argparse.Namespace) -> dict[str, Any]:
    models: dict[str, Any] = {
        "Logistic Regression (flattened)": Pipeline(
            [
                ("scale", StandardScaler()),
                ("classifier", LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=args.seed,
                )),
            ]
        ),
        "Random Forest (engineered features)": RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=args.n_jobs,
            random_state=args.seed,
        ),
    }

    if not args.skip_minirocket:
        try:
            from aeon.classification.convolution_based import MiniRocketClassifier

            models["MiniRocket"] = MiniRocketClassifier(
                n_kernels=args.n_kernels,
                n_jobs=args.n_jobs,
                random_state=args.seed,
            )
        except ImportError as exc:
            logging.warning("MiniRocket is unavailable and will be skipped: %s", exc)
    return models


def model_input(model_name: str, x: np.ndarray) -> np.ndarray:
    if model_name.startswith("Random Forest"):
        return extract_handcrafted_features(x)
    if model_name == "MiniRocket":
        return x[:, np.newaxis, :]
    return x


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict[str, float]:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        try:
            result["roc_auc"] = float(roc_auc_score(y_true == sorted(np.unique(y_true))[-1], scores))
        except ValueError:
            pass
    return result


def get_positive_scores(model: Any, x: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return np.asarray(probabilities[:, -1])
    if hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(x))
        if decision.ndim == 1:
            return decision
        if decision.ndim == 2 and decision.shape[1] >= 2:
            return decision[:, -1]
    return None


def save_exploration_outputs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
) -> None:
    counts = pd.DataFrame(
        {
            "split": ["train"] * len(np.unique(y_train)) + ["test"] * len(np.unique(y_test)),
            "class_label": list(sorted(np.unique(y_train))) + list(sorted(np.unique(y_test))),
            "count": [int(np.sum(y_train == label)) for label in sorted(np.unique(y_train))]
            + [int(np.sum(y_test == label)) for label in sorted(np.unique(y_test))],
        }
    )
    counts.to_csv(output_dir / "class_distribution.csv", index=False)

    summary = {
        "train_cases": int(len(x_train)),
        "test_cases": int(len(x_test)),
        "series_length": int(x_train.shape[1]),
        "n_classes": int(len(np.unique(y_train))),
        "class_labels": sorted(np.unique(y_train).tolist()),
        "train_class_counts": {str(label): int(np.sum(y_train == label)) for label in sorted(np.unique(y_train))},
        "test_class_counts": {str(label): int(np.sum(y_test == label)) for label in sorted(np.unique(y_test))},
        "train_missing_values": int(np.isnan(x_train).sum()),
        "test_missing_values": int(np.isnan(x_test).sum()),
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, labels, title in zip(axes, (y_train, y_test), ("Training set", "Official test set")):
        unique, class_counts = np.unique(labels, return_counts=True)
        ax.bar(unique.astype(str), class_counts)
        ax.set_title(title)
        ax.set_xlabel("Class label")
        ax.set_ylabel("Number of series")
    fig.suptitle("FordA class distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "class_distribution.png", dpi=160)
    plt.close(fig)

    rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for ax, label in zip(axes.flat, sorted(np.unique(y_train))):
        indices = np.flatnonzero(y_train == label)
        selected = rng.choice(indices, size=min(4, len(indices)), replace=False)
        for index in selected:
            ax.plot(x_train[index], alpha=0.65, linewidth=0.8)
        ax.set_title(f"Class {label}: sample series")
        ax.set_xlabel("Measurement index")
        ax.set_ylabel("Signal value")
    for ax in axes.flat[len(np.unique(y_train)):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "sample_series.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label in sorted(np.unique(y_train)):
        class_series = x_train[y_train == label]
        mean = class_series.mean(axis=0)
        std = class_series.std(axis=0)
        ax.plot(mean, label=f"Class {label}")
        ax.fill_between(np.arange(x_train.shape[1]), mean - std, mean + std, alpha=0.18)
    ax.set_title("Class-wise mean signal with ±1 standard deviation")
    ax.set_xlabel("Measurement index")
    ax.set_ylabel("Signal value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "class_mean_profiles.png", dpi=160)
    plt.close(fig)


def evaluate_models(
    models: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any], pd.DataFrame]:
    indices = np.arange(len(y_train))
    fit_indices, validation_indices = train_test_split(
        indices,
        test_size=args.validation_size,
        random_state=args.seed,
        stratify=y_train,
    )
    rows: list[dict[str, Any]] = []
    successful: dict[str, Any] = {}

    for model_name, model in models.items():
        logging.info("Validation fit: %s", model_name)
        try:
            x_fit = model_input(model_name, x_train[fit_indices])
            x_validation = model_input(model_name, x_train[validation_indices])
            model.fit(x_fit, y_train[fit_indices])
            predictions = model.predict(x_validation)
            scores = get_positive_scores(model, x_validation)
            metrics = calculate_metrics(y_train[validation_indices], predictions, scores)
            rows.append({"model": model_name, **metrics, "status": "ok"})
            successful[model_name] = model
            logging.info("%s validation macro-F1: %.4f", model_name, metrics["macro_f1"])
        except Exception as exc:  # Keep other benchmark models usable if one fails.
            logging.exception("Model failed during validation: %s", model_name)
            rows.append({"model": model_name, "macro_f1": np.nan, "status": f"failed: {exc}"})

    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, na_position="last")
    if not successful:
        raise RuntimeError("All classifiers failed. Review the error messages above.")
    best_name = results.loc[results["status"] == "ok"].iloc[0]["model"]
    return str(best_name), successful, results


def final_test_evaluation(
    model_name: str,
    model: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
) -> dict[str, float]:
    logging.info("Refitting selected model on the complete official training set: %s", model_name)
    train_input = model_input(model_name, x_train)
    test_input = model_input(model_name, x_test)
    model.fit(train_input, y_train)
    predictions = model.predict(test_input)
    scores = get_positive_scores(model, test_input)
    metrics = calculate_metrics(y_test, predictions, scores)

    pd.DataFrame(
        {
            "actual_label": y_test,
            "predicted_label": predictions,
            "correct": y_test == predictions,
        }
    ).to_csv(output_dir / "test_predictions.csv", index=False)

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")

    labels = sorted(np.unique(np.concatenate([y_train, y_test])))
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    ).to_csv(output_dir / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"FordA official test — {model_name}")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    if scores is not None and len(labels) == 2:
        try:
            fig, ax = plt.subplots(figsize=(6, 5))
            RocCurveDisplay.from_predictions(y_test == labels[-1], scores, ax=ax)
            ax.set_title(f"ROC curve — {model_name}")
            fig.tight_layout()
            fig.savefig(output_dir / "figures" / "roc_curve.png", dpi=160)
            plt.close(fig)
        except ValueError as exc:
            logging.warning("Could not create ROC curve: %s", exc)

    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as target:
        json.dump({"selected_model": model_name, **metrics}, target, indent=2)
    joblib.dump({"model_name": model_name, "model": model}, output_dir / "best_model.joblib")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FordA time-series classification benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--refresh", action="store_true", help="Download the Zenodo files again.")
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--n-kernels", type=int, default=10000, help="MiniRocket kernel count.")
    parser.add_argument("--rf-trees", type=int, default=400)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--skip-minirocket", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Use a smaller validation experiment.")
    args = parser.parse_args()
    if not 0.05 <= args.validation_size <= 0.45:
        parser.error("--validation-size must be between 0.05 and 0.45.")
    if args.n_kernels < 1 or args.rf_trees < 1 or args.n_jobs == 0:
        parser.error("--n-kernels and --rf-trees must be positive; --n-jobs cannot be zero.")
    if args.quick:
        args.n_kernels = min(args.n_kernels, 2000)
        args.rf_trees = min(args.rf_trees, 120)
    return args


def main() -> None:
    configure_logging()
    args = parse_args()
    ensure_directories(args.data_dir, args.output_dir)

    train_path, test_path = download_dataset(args.data_dir, refresh=args.refresh)
    x_train, y_train, x_test, y_test = load_dataset(train_path, test_path)
    logging.info(
        "Loaded FordA: train=%s, test=%s, series_length=%s, classes=%s",
        x_train.shape[0], x_test.shape[0], x_train.shape[1], sorted(np.unique(y_train)),
    )
    save_exploration_outputs(x_train, y_train, x_test, y_test, args.output_dir)

    models = build_models(args)
    best_name, successful_models, validation_results = evaluate_models(
        models, x_train, y_train, args
    )
    validation_results.to_csv(args.output_dir / "validation_metrics.csv", index=False)
    logging.info("Selected model based on validation macro-F1: %s", best_name)

    final_metrics = final_test_evaluation(
        best_name,
        successful_models[best_name],
        x_train,
        y_train,
        x_test,
        y_test,
        args.output_dir,
    )

    summary = {
        "dataset": "FordA",
        "source": f"https://zenodo.org/records/{ZENODO_RECORD_ID}",
        "selected_model": best_name,
        "validation_size": args.validation_size,
        "seed": args.seed,
        "validation_models": validation_results.to_dict(orient="records"),
        "official_test_metrics": final_metrics,
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Project complete. Results are available in %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
