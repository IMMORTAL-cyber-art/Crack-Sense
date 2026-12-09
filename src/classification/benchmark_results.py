"""Load and cross-check artifacts from a completed classification benchmark run."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT


ARCHITECTURES = ("resnet50", "mobilenetv2", "efficientnet_b0")
LABELS = ("non_crack", "crack")
METRIC_KEYS = ("loss", "accuracy", "precision", "recall", "f1_score", "sample_count")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required benchmark artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"Benchmark artifact mismatch for {label}: {actual} != {expected}")


def _metrics_from_confusion(cm: dict[str, Any]) -> dict[str, float | int]:
    tn, fp, fn, tp = (int(cm[key]) for key in ("tn", "fp", "fn", "tp"))
    count = tn + fp + fn + tp
    accuracy = (tn + tp) / count if count else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1_score": f1, "sample_count": count}


def _validate_metrics(actual: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    for key, value in expected.items():
        if key in actual:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                _close(actual[key], value, f"{context}.{key}")
            elif actual[key] != value:
                raise ValueError(f"Benchmark artifact mismatch for {context}.{key}: {actual[key]} != {value}")


def _prediction_metrics(
    csv_path: Path,
    *,
    expected_test_labels: dict[str, int],
) -> dict[str, Any]:
    confusion = [[0, 0], [0, 0]]
    count = 0
    seen_paths: set[str] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "true_label", "predicted_label", "probability_non_crack", "probability_crack"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Prediction CSV has unexpected columns: {csv_path}")
        for row in reader:
            actual = int(row["true_label"])
            predicted = int(row["predicted_label"])
            if actual not in (0, 1) or predicted not in (0, 1):
                raise ValueError(f"Invalid class ID in prediction CSV: {csv_path}")
            if not row["image_path"]:
                raise ValueError(f"Missing sample path in prediction CSV: {csv_path}")
            normalized_path = str(Path(row["image_path"]).resolve()).casefold()
            if normalized_path not in expected_test_labels:
                raise ValueError(f"Prediction CSV contains a path outside the supplied test split: {row['image_path']}")
            if normalized_path in seen_paths:
                raise ValueError(f"Prediction CSV repeats a test image: {row['image_path']}")
            if expected_test_labels[normalized_path] != actual:
                raise ValueError(f"Prediction true label disagrees with the manifest for {row['image_path']}")
            seen_paths.add(normalized_path)
            p0, p1 = float(row["probability_non_crack"]), float(row["probability_crack"])
            if not (math.isfinite(p0) and math.isfinite(p1) and -1e-7 <= p0 <= 1 + 1e-7 and -1e-7 <= p1 <= 1 + 1e-7):
                raise ValueError(f"Invalid class probability in prediction CSV: {csv_path}")
            confusion[actual][predicted] += 1
            count += 1
    cm = {
        "labels": list(LABELS),
        "tn": confusion[0][0],
        "fp": confusion[0][1],
        "fn": confusion[1][0],
        "tp": confusion[1][1],
    }
    values = _metrics_from_confusion(cm)
    if seen_paths != set(expected_test_labels):
        raise ValueError(f"Prediction CSV does not cover the complete test split: {csv_path}")
    return {**values, "confusion_matrix": cm, "sample_count": count}


def load_verified_classification_benchmark(
    summary_path: str | Path,
    *,
    expected_test_count: int = 150,
) -> dict[str, Any]:
    """Load a benchmark summary only after checking histories, metrics and predictions agree."""
    summary_path = Path(summary_path)
    if not summary_path.is_absolute():
        summary_path = PROJECT_ROOT / summary_path
    summary = _read_json(summary_path)
    run_dir = Path(summary.get("run_directory", summary_path.parent))
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    if run_dir.resolve() != summary_path.parent.resolve():
        raise ValueError("Benchmark summary run_directory does not match its artifact directory.")

    run_status = _read_json(run_dir / "run_status.json")
    config = _read_json(run_dir / "config.json")
    if run_status.get("status") != "complete":
        raise ValueError(f"Benchmark run is not complete: {run_status.get('status')}")
    if not run_status.get("test_evaluation_started_after_all_model_selection"):
        raise ValueError("Run does not confirm validation selection completed before test evaluation.")
    if not summary.get("validation_model_selection_complete_before_test"):
        raise ValueError("Summary does not confirm test evaluation followed all validation selections.")
    if summary.get("split_counts") != {"train": 700, "validation": 150, "test": 150}:
        raise ValueError(f"Unexpected benchmark splits: {summary.get('split_counts')}")
    if run_status.get("split_counts") != summary["split_counts"]:
        raise ValueError("Run status split counts differ from summary.")

    pack_root = PROJECT_ROOT / config["dataset_pack"]
    manifest_path = pack_root / config["manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark manifest is missing: {manifest_path}")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    recorded_hash = (run_dir / "dataset_manifest.sha256").read_text(encoding="ascii").strip()
    if manifest_hash != recorded_hash:
        raise ValueError("Current classification manifest does not match the hash recorded for this benchmark run.")
    split_counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {"crack": 0, "non_crack": 0}
    expected_test_labels: dict[str, int] = {}
    label_ids = {str(key): int(value) for key, value in config["labels"].items()}
    with manifest_path.open("r", newline="", encoding="utf-8") as manifest_file:
        for record in csv.DictReader(manifest_file):
            split = record["split"]
            label_name = record["label"]
            if split not in split_counts or label_name not in label_ids:
                raise ValueError(f"Unexpected split or label in manifest: {record}")
            split_counts[split] += 1
            class_counts[label_name] += 1
            if split == "test":
                image_path = (pack_root / record["pack_relative_path"]).resolve()
                expected_test_labels[str(image_path).casefold()] = label_ids[label_name]
    if split_counts != {"train": 700, "val": 150, "test": 150}:
        raise ValueError(f"Manifest split counts changed: {split_counts}")
    if class_counts != {"crack": 500, "non_crack": 500}:
        raise ValueError(f"Manifest class balance changed: {class_counts}")

    results_by_name = {item.get("architecture"): item for item in summary.get("results", [])}
    if set(results_by_name) != set(ARCHITECTURES):
        raise ValueError(f"Expected result entries for {ARCHITECTURES}; got {sorted(results_by_name)}")

    verified_results = []
    for architecture in ARCHITECTURES:
        result = results_by_name[architecture]
        model_dir = run_dir / architecture
        model_config = _read_json(model_dir / "config.json")
        history = _read_json(model_dir / "training_history.json")
        selection = _read_json(model_dir / "validation_selection.json")
        final_metrics = _read_json(model_dir / "final_test_metrics.json")
        checkpoint = PROJECT_ROOT / result["checkpoint_path"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Selected model checkpoint is missing: {checkpoint}")
        if checkpoint.stat().st_size != int(result["checkpoint_size_bytes"]):
            raise ValueError(f"Checkpoint size in summary does not match file for {architecture}.")
        if model_config.get("architecture") != architecture or model_config.get("seed") != summary.get("seed"):
            raise ValueError(f"Model config does not match run for {architecture}.")
        if not isinstance(history, list) or not history:
            raise ValueError(f"Training history is missing for {architecture}.")
        if int(result["best_epoch"]) != int(selection["best_epoch"]):
            raise ValueError(f"Best epoch differs between summary and selection artifact for {architecture}.")
        min_loss_row = min(history, key=lambda row: float(row["validation_loss"]))
        if int(min_loss_row["epoch"]) != int(result["best_epoch"]):
            raise ValueError(f"Best checkpoint is not the minimum-validation-loss epoch for {architecture}.")
        _close(result["best_validation_loss"], min_loss_row["validation_loss"], f"{architecture}.best_validation_loss")
        val_metrics = result["best_validation_metrics"]
        _validate_metrics(val_metrics, _metrics_from_confusion(val_metrics["confusion_matrix"]), f"{architecture}.validation")
        for metric_key, history_key in (
            ("loss", "validation_loss"), ("accuracy", "validation_accuracy"),
            ("precision", "validation_precision"), ("recall", "validation_recall"), ("f1_score", "validation_f1"),
        ):
            _close(val_metrics[metric_key], min_loss_row[history_key], f"{architecture}.validation.{metric_key}")
        _validate_metrics(selection.get("best_validation_metrics", {}), val_metrics, f"{architecture}.selection")

        prediction_path = PROJECT_ROOT / result["test_predictions_path"]
        prediction_metrics = _prediction_metrics(
            prediction_path,
            expected_test_labels=expected_test_labels,
        )
        if prediction_metrics["sample_count"] != expected_test_count:
            raise ValueError(f"Expected {expected_test_count} test predictions for {architecture}, got {prediction_metrics['sample_count']}.")
        test_metrics = result["test_metrics"]
        _validate_metrics(test_metrics, prediction_metrics, f"{architecture}.test_predictions")
        if test_metrics.get("confusion_matrix") != prediction_metrics["confusion_matrix"]:
            raise ValueError(f"Test confusion matrix does not match prediction CSV for {architecture}.")
        _validate_metrics(final_metrics.get("test_metrics", {}), test_metrics, f"{architecture}.final_test_metrics")

        best_epoch_row = min_loss_row
        memory_rows = [row.get("gpu_memory", {}) for row in history]
        verified_results.append({
            **result,
            "model_config": model_config,
            "epoch_history": history,
            "best_epoch_train_loss": float(best_epoch_row["train_loss"]),
            "checkpoint_size_bytes_verified": checkpoint.stat().st_size,
            "peak_allocated_gib": max(float(row.get("peak_allocated_gib", 0.0)) for row in memory_rows),
            "peak_reserved_gib": max(float(row.get("peak_reserved_gib", 0.0)) for row in memory_rows),
            "test_prediction_count_verified": prediction_metrics["sample_count"],
        })

    selected = min(verified_results, key=lambda row: float(row["best_validation_loss"]))
    if config.get("selection_metric") != "validation_loss_minimize":
        raise ValueError(f"Unexpected model selection criterion: {config.get('selection_metric')}")
    return {
        **summary,
        "summary_path": summary_path,
        "run_status": run_status,
        "config": config,
        "manifest_split_counts": split_counts,
        "manifest_class_counts": class_counts,
        "results": verified_results,
        "selected_model": selected["architecture"],
        "verification_status": "PASS",
    }
