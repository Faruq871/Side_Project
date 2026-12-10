from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.dummy import DummyClassifier


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
DATABASE = "mitdb"
DATABASE_VERSION = "1.0.0"
SAMPLING_RATE = 360

# The 48 record names in the official MIT-BIH Arrhythmia Database.
RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107",
    "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

# AAMI-style beat groupings used for this educational classification task.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
CLASS_ORDER = ["N", "S", "V", "F", "Q"]
CLASS_NAMES = {
    "N": "Non-ectopic beat",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion beat",
    "Q": "Unknown or paced beat",
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and classify ECG beats from the MIT-BIH Arrhythmia Database."
    )
    parser.add_argument(
        "--records", nargs="+", default=RECORDS,
        help="Record IDs to download and analyze. Defaults to all 48 records.",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Download the selected records again, replacing local copies.",
    )
    parser.add_argument(
        "--max-per-class", type=int, default=3000,
        help="Maximum number of training beats retained per class (0 keeps all).",
    )
    parser.add_argument(
        "--test-fold", type=int, default=0, choices=range(5),
        help="Held-out fold from a five-fold StratifiedGroupKFold split (0-4).",
    )
    parser.add_argument(
        "--pre-seconds", type=float, default=0.20,
        help="Seconds retained before each annotated beat location.",
    )
    parser.add_argument(
        "--post-seconds", type=float, default=0.40,
        help="Seconds retained after each annotated beat location.",
    )
    parser.add_argument(
        "--no-filter", action="store_true",
        help="Skip the 0.5-40 Hz Butterworth bandpass filter.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def ensure_directories() -> None:
    for directory in (RAW_DIR, OUTPUT_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def download_records(records: Iterable[str], refresh: bool = False) -> None:
    """Download WFDB signal, header, and reference annotation files from PhysioNet."""
    selected = [str(record) for record in records]
    required_extensions = ("hea", "dat", "atr")
    incomplete_before_download = [
        record for record in selected
        if not all((RAW_DIR / f"{record}.{extension}").exists() for extension in required_extensions)
    ]
    if refresh or incomplete_before_download:
        logging.info("Downloading %d MIT-BIH records from PhysioNet...", len(selected))
        wfdb.dl_database(
            DATABASE,
            str(RAW_DIR),
            records=selected,
            annotators=["atr"],
            keep_subdirs=False,
            overwrite=refresh,
        )
    else:
        logging.info("All requested record files are already present in %s", RAW_DIR)

    incomplete = [
        record for record in selected
        if not all((RAW_DIR / f"{record}.{extension}").exists() for extension in ("hea", "dat", "atr"))
    ]
    if incomplete:
        raise RuntimeError(
            "Some WFDB files are missing after download: " + ", ".join(incomplete)
        )


def bandpass_filter(signal: np.ndarray, fs: int) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to an ECG channel."""
    sos = butter(3, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal.astype(np.float64, copy=False))


def select_channel(record: wfdb.Record) -> tuple[np.ndarray, str]:
    signal = np.asarray(record.p_signal, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] == 0:
        raise ValueError("The WFDB record does not contain a usable ECG signal.")
    names = [str(name).upper() for name in (record.sig_name or [])]
    preferred = next((i for i, name in enumerate(names) if name == "MLII"), 0)
    channel_name = names[preferred] if preferred < len(names) else f"channel_{preferred}"
    return signal[:, preferred], channel_name


def extract_record_beats(
    record_id: str,
    pre_seconds: float,
    post_seconds: float,
    apply_filter: bool,
) -> tuple[np.ndarray, list[dict[str, object]], dict[str, object]]:
    """Extract R-peak-centred beat windows and their AAMI-style reference labels."""
    record_path = RAW_DIR / record_id
    record = wfdb.rdrecord(str(record_path), physical=True)
    annotation = wfdb.rdann(str(record_path), "atr")
    fs = int(round(float(record.fs)))
    signal, channel_name = select_channel(record)
    if apply_filter:
        signal = bandpass_filter(signal, fs)

    pre = int(round(pre_seconds * fs))
    post = int(round(post_seconds * fs))
    window_size = pre + post
    if pre < 1 or post < 1:
        raise ValueError("Both beat-window durations must be positive.")

    features: list[np.ndarray] = []
    metadata: list[dict[str, object]] = []
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        label = AAMI_MAP.get(symbol)
        sample = int(sample)
        if label is None or sample - pre < 0 or sample + post > len(signal):
            continue

        beat = signal[sample - pre: sample + post].astype(np.float32, copy=True)
        if beat.size != window_size or not np.isfinite(beat).all():
            continue

        # Per-beat centering and scale normalization emphasize morphology.
        beat -= np.median(beat)
        scale = float(np.std(beat))
        if scale <= 1e-8:
            continue
        beat /= scale
        features.append(beat)
        metadata.append({
            "record": record_id,
            "sample": sample,
            "time_seconds": sample / fs,
            "annotation_symbol": symbol,
            "class": label,
        })

    if not features:
        raise RuntimeError(f"No valid annotated beats were extracted from record {record_id}.")

    record_summary = {
        "record": record_id,
        "sampling_rate_hz": fs,
        "signal_samples": int(len(signal)),
        "duration_minutes": len(signal) / fs / 60.0,
        "channels": int(record.n_sig),
        "selected_channel": channel_name,
        "extracted_beats": len(features),
    }
    return np.vstack(features).astype(np.float32), metadata, record_summary


def extract_dataset(
    records: list[str],
    pre_seconds: float,
    post_seconds: float,
    apply_filter: bool,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    feature_blocks: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for record_id in records:
        logging.info("Reading record %s", record_id)
        features, metadata, summary = extract_record_beats(
            record_id, pre_seconds, post_seconds, apply_filter
        )
        feature_blocks.append(features)
        metadata_rows.extend(metadata)
        summaries.append(summary)

    X = np.concatenate(feature_blocks, axis=0)
    metadata_frame = pd.DataFrame(metadata_rows)
    summary_frame = pd.DataFrame(summaries)
    return X, metadata_frame, summary_frame


def make_subject_groups(record_ids: pd.Series) -> np.ndarray:
    """Keep records 201 and 202 together because they belong to one subject."""
    return np.asarray([
        "subject_201_202" if record in {"201", "202"} else f"record_{record}"
        for record in record_ids.astype(str)
    ])


def cap_training_data(
    X: np.ndarray,
    y: np.ndarray,
    max_per_class: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_per_class <= 0:
        return X, y
    rng = np.random.default_rng(random_state)
    selected: list[np.ndarray] = []
    for label in CLASS_ORDER:
        indices = np.flatnonzero(y == label)
        if len(indices) > max_per_class:
            indices = rng.choice(indices, size=max_per_class, replace=False)
        selected.append(indices)
    if not selected or sum(len(part) for part in selected) == 0:
        raise RuntimeError("No training beats remain after applying the class cap.")
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return X[indices], y[indices]


def save_dataset_outputs(
    metadata: pd.DataFrame,
    record_summary: pd.DataFrame,
    X: np.ndarray,
    pre_seconds: float,
) -> None:
    record_summary.to_csv(OUTPUT_DIR / "record_summary.csv", index=False)
    distribution = (
        metadata["class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        .rename_axis("class").reset_index(name="beats")
    )
    distribution["class_name"] = distribution["class"].map(CLASS_NAMES)
    distribution["percentage"] = distribution["beats"] / max(len(metadata), 1) * 100
    distribution.to_csv(OUTPUT_DIR / "beat_class_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(distribution["class"], distribution["beats"])
    ax.set(title="MIT-BIH Beat Class Distribution", xlabel="AAMI-style class", ylabel="Beat count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "class_distribution.png", dpi=160)
    plt.close(fig)

    # Plot mean normalized beat morphology, with one standard-deviation bands.
    fig, ax = plt.subplots(figsize=(10, 6))
    time_axis = np.arange(X.shape[1]) / SAMPLING_RATE - pre_seconds
    labels = metadata["class"].to_numpy()
    rng = np.random.default_rng(42)
    for label in CLASS_ORDER:
        indices = np.flatnonzero(labels == label)
        if len(indices) == 0:
            continue
        if len(indices) > 2500:
            indices = rng.choice(indices, 2500, replace=False)
        subset = X[indices]
        mean_wave = subset.mean(axis=0)
        std_wave = subset.std(axis=0)
        ax.plot(time_axis, mean_wave, label=f"{label} — {CLASS_NAMES[label]}")
        ax.fill_between(time_axis, mean_wave - std_wave, mean_wave + std_wave, alpha=0.12)
    ax.axvline(0, linestyle="--", linewidth=1, alpha=0.7)
    ax.set(
        title="Mean Normalized ECG Beat Morphology by Class",
        xlabel="Time relative to annotated beat location (seconds)",
        ylabel="Normalized amplitude",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "beat_morphology_by_class.png", dpi=160)
    plt.close(fig)


def save_example_record_plot(record_id: str, apply_filter: bool) -> None:
    record_path = RAW_DIR / record_id
    record = wfdb.rdrecord(str(record_path), physical=True)
    annotation = wfdb.rdann(str(record_path), "atr")
    fs = int(round(float(record.fs)))
    signal, channel_name = select_channel(record)
    if apply_filter:
        signal = bandpass_filter(signal, fs)

    samples_to_plot = min(len(signal), fs * 12)
    time_axis = np.arange(samples_to_plot) / fs
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(time_axis, signal[:samples_to_plot], linewidth=0.8)
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        sample = int(sample)
        label = AAMI_MAP.get(symbol)
        if label is not None and 0 <= sample < samples_to_plot:
            ax.scatter(sample / fs, signal[sample], s=18, label=label)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), ncol=5, fontsize=8, title="Beat class")
    ax.set(
        title=f"MIT-BIH Record {record_id}: ECG with Reference Beat Annotations ({channel_name})",
        xlabel="Time (seconds)", ylabel="Amplitude (mV)",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"ecg_record_{record_id}.png", dpi=160)
    plt.close(fig)


def train_and_evaluate(
    X: np.ndarray,
    metadata: pd.DataFrame,
    test_fold: int,
    max_per_class: int,
    random_state: int,
) -> None:
    y = metadata["class"].to_numpy()
    groups = make_subject_groups(metadata["record"])
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise RuntimeError("At least two independent record groups are required for evaluation.")
    n_splits = min(5, n_groups)
    if test_fold >= n_splits:
        raise ValueError(f"--test-fold must be between 0 and {n_splits - 1} for this record selection.")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(X, y, groups=groups))
    train_indices, test_indices = splits[test_fold]

    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    X_train, y_train = cap_training_data(X_train, y_train, max_per_class, random_state)

    logging.info(
        "Training on %d beats; evaluating on %d beats across %d held-out record groups.",
        len(y_train), len(y_test), len(np.unique(groups[test_indices])),
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "dataset": "MIT-BIH Arrhythmia Database",
        "database_version": DATABASE_VERSION,
        "test_fold": int(test_fold),
        "n_splits": int(n_splits),
        "training_beats_after_cap": int(len(y_train)),
        "test_beats": int(len(y_test)),
        "training_record_groups": int(len(np.unique(groups[train_indices]))),
        "test_record_groups": int(len(np.unique(groups[test_indices]))),
        "baseline_majority_accuracy": float(accuracy_score(y_test, baseline_predictions)),
        "baseline_majority_macro_f1": float(f1_score(
            y_test, baseline_predictions, labels=CLASS_ORDER, average="macro", zero_division=0
        )),
        "random_forest_accuracy": float(accuracy_score(y_test, predictions)),
        "random_forest_balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "random_forest_macro_f1": float(f1_score(
            y_test, predictions, labels=CLASS_ORDER, average="macro", zero_division=0
        )),
        "random_state": int(random_state),
        "model": "RandomForestClassifier",
    }
    with (OUTPUT_DIR / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for label in CLASS_ORDER:
        item = report[label]
        report_rows.append({
            "class": label,
            "class_name": CLASS_NAMES[label],
            "precision": item["precision"],
            "recall": item["recall"],
            "f1_score": item["f1-score"],
            "support": int(item["support"]),
        })
    for average in ("macro avg", "weighted avg"):
        item = report[average]
        report_rows.append({
            "class": average,
            "class_name": average,
            "precision": item["precision"],
            "recall": item["recall"],
            "f1_score": item["f1-score"],
            "support": int(item["support"]),
        })
    pd.DataFrame(report_rows).to_csv(OUTPUT_DIR / "classification_report.csv", index=False)

    matrix = confusion_matrix(y_test, predictions, labels=CLASS_ORDER)
    pd.DataFrame(matrix, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv", index_label="actual"
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, interpolation="nearest")
    fig.colorbar(image, ax=ax, label="Beat count")
    ax.set(
        title="Random Forest — Confusion Matrix",
        xlabel="Predicted class", ylabel="True class",
        xticks=np.arange(len(CLASS_ORDER)), yticks=np.arange(len(CLASS_ORDER)),
    )
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_yticklabels(CLASS_ORDER)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column, row, f"{matrix[row, column]:,}",
                ha="center", va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    predictions_frame = metadata.iloc[test_indices].copy().reset_index(drop=True)
    predictions_frame["predicted_class"] = predictions
    predictions_frame.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    joblib.dump(model, OUTPUT_DIR / "ecg_beat_random_forest.joblib")

    logging.info("Evaluation results:")
    logging.info("  Random Forest accuracy: %.4f", metrics["random_forest_accuracy"])
    logging.info("  Random Forest balanced accuracy: %.4f", metrics["random_forest_balanced_accuracy"])
    logging.info("  Random Forest macro F1: %.4f", metrics["random_forest_macro_f1"])
    logging.info("Outputs saved to %s", OUTPUT_DIR)


def main() -> None:
    configure_logging()
    args = parse_args()
    ensure_directories()

    records = [str(record) for record in args.records]
    invalid = sorted(set(records) - set(RECORDS))
    if invalid:
        raise ValueError("Unknown MIT-BIH record IDs: " + ", ".join(invalid))
    if len(set(records)) != len(records):
        raise ValueError("Record IDs must be unique.")

    download_records(records, refresh=args.refresh)
    X, metadata, record_summary = extract_dataset(
        records=records,
        pre_seconds=args.pre_seconds,
        post_seconds=args.post_seconds,
        apply_filter=not args.no_filter,
    )
    save_dataset_outputs(metadata, record_summary, X, args.pre_seconds)
    save_example_record_plot(records[0], apply_filter=not args.no_filter)
    train_and_evaluate(
        X=X,
        metadata=metadata,
        test_fold=args.test_fold,
        max_per_class=args.max_per_class,
        random_state=args.random_state,
    )

    logging.info("Completed: %d beats extracted from %d records.", len(metadata), len(records))


if __name__ == "__main__":
    main()
