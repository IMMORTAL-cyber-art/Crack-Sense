"""Manifest-preserving SDNET pack benchmark; training requires explicit --execute."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import time
import uuid
from typing import Any

import numpy as np

from src.classification.pack import audit_classification_pack, require_valid_classification_pack


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "classification_benchmark_1000.json"


def _torch_stack():
    try:
        import torch
        import torchvision.models as models
    except Exception as exc:
        raise RuntimeError(f"CUDA-capable PyTorch and torchvision are required: {exc}") from exc
    return torch, models


def _weights_inventory(torch, models) -> dict[str, dict[str, Any]]:
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    enums = {
        "resnet50": models.ResNet50_Weights.DEFAULT,
        "mobilenetv2": models.MobileNet_V2_Weights.DEFAULT,
        "efficientnet_b0": models.EfficientNet_B0_Weights.DEFAULT,
    }
    result = {}
    for name, weight_enum in enums.items():
        filename = Path(weight_enum.url).name
        path = cache / filename
        result[name] = {
            "weight_name": weight_enum.name,
            "url": weight_enum.url,
            "cache_path": str(path),
            "available_locally": path.is_file() and path.stat().st_size > 0,
        }
    return result


def build_preflight(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read-only readiness check. It does not instantiate pretrained models or download weights."""
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    pack_root = (PROJECT_ROOT / config["dataset_pack"]).resolve()
    audit = audit_classification_pack(pack_root, decode_images=True)
    dependencies: dict[str, bool] = {}
    dependency_errors: list[str] = []
    try:
        torch, models = _torch_stack()
        dependencies["torch"] = True
        dependencies["torchvision"] = models is not None
        cuda_available = bool(torch.cuda.is_available())
        device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
        cuda_version = torch.version.cuda
        if cuda_available:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            gpu_memory = {"free_gib": round(free_bytes / (1024**3), 2), "total_gib": round(total_bytes / (1024**3), 2)}
        else:
            gpu_memory = None
        weights = _weights_inventory(torch, models)
    except Exception as exc:
        dependencies["torch"] = False
        dependencies["torchvision"] = False
        cuda_available = False
        device_name = "Unavailable"
        cuda_version = None
        gpu_memory = None
        weights = {}
        dependency_errors.append(str(exc))

    try:
        import albumentations  # noqa: F401
        augmentation_available = True
    except ImportError:
        augmentation_available = False
    dependencies["albumentations"] = augmentation_available
    if config.get("augmentation") and not augmentation_available:
        dependency_errors.append("Albumentations v2 is required for the configured train-only augmentation pipeline.")

    missing_weights = [name for name, item in weights.items() if not item["available_locally"]]
    if missing_weights:
        dependency_errors.append("ImageNet weights are not cached locally: " + ", ".join(missing_weights))

    memory_report_path = PROJECT_ROOT / "reports" / "training" / "CLASSIFICATION_GPU_MEMORY_PREFLIGHT.json"
    memory_preflight: dict[str, Any] | None = None
    if memory_report_path.is_file():
        try:
            memory_preflight = json.loads(memory_report_path.read_text(encoding="utf-8"))
            tested_architectures = {
                model.get("architecture"): model
                for model in memory_preflight.get("models", [])
            }
            configured_batch = int(config["batch_size"])
            for architecture in config["architectures"]:
                evidence = tested_architectures.get(architecture)
                passed_at_batch = evidence and any(
                    attempt.get("batch_size") == configured_batch and attempt.get("status") == "PASS"
                    for attempt in evidence.get("attempts", [])
                )
                if not passed_at_batch:
                    dependency_errors.append(
                        f"GPU memory preflight has not passed {architecture} at configured batch size {configured_batch}."
                    )
        except (OSError, ValueError, TypeError) as exc:
            dependency_errors.append(f"GPU memory preflight report is unreadable: {exc}")
            memory_preflight = None
    else:
        dependency_errors.append("GPU memory preflight is missing; run scripts/classification_gpu_memory_preflight.py first.")
    if not audit.get("status") == "PASS":
        dependency_errors.append("The classification pack audit failed; inspect dataset integration report.")

    output_root = PROJECT_ROOT / config["output_root"]
    return {
        "experiment_name": config["experiment_name"],
        "config_path": str(config_path.resolve()),
        "dataset_audit_status": audit.get("status"),
        "dataset_counts": audit.get("split_counts", {}),
        "dataset_labels": audit.get("label_counts", {}),
        "device": device_name,
        "cuda_available": cuda_available,
        "torch_cuda_version": cuda_version,
        "gpu_memory": gpu_memory,
        "dependencies": dependencies,
        "pretrained_weights": weights,
        "missing_pretrained_weights": missing_weights,
        "gpu_memory_preflight": {
            "report_path": str(memory_report_path),
            "configured_batch_size": int(config["batch_size"]),
            "evidence": memory_preflight,
        },
        "output_root": str(output_root),
        "output_root_exists": output_root.exists(),
        "would_overwrite_existing_outputs": False,
        "training_started": False,
        "ready_to_train": not dependency_errors,
        "blocking_items": dependency_errors,
    }


def _seed_everything(seed: int, torch) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _evaluate(
    model, loader, criterion, device, torch, *, measure_latency: bool = False,
    collect_predictions: bool = False,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    count = 0
    confusion = np.zeros((2, 2), dtype=np.int64)
    forward_seconds = 0.0
    prediction_rows: list[dict[str, Any]] = []
    dataset_records = getattr(getattr(loader, "dataset", None), "records", [])
    sample_offset = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if measure_latency and device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            logits = model(images)
            if measure_latency and device.type == "cuda":
                torch.cuda.synchronize(device)
            if measure_latency:
                forward_seconds += time.perf_counter() - t0
            loss_sum += float(criterion(logits, labels).item()) * len(labels)
            predictions = logits.argmax(dim=1)
            if collect_predictions:
                probabilities = torch.softmax(logits, dim=1).detach().cpu().tolist()
                for offset, (actual, predicted, probability) in enumerate(zip(
                    labels.cpu().tolist(), predictions.cpu().tolist(), probabilities
                )):
                    record = dataset_records[sample_offset + offset]
                    image_path = record[0] if isinstance(record, (tuple, list)) else record["path"]
                    prediction_rows.append({
                        "image_path": str(image_path),
                        "true_label": int(actual),
                        "predicted_label": int(predicted),
                        "probability_non_crack": float(probability[0]),
                        "probability_crack": float(probability[1]),
                    })
                sample_offset += len(labels)
            for actual, predicted in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[int(actual), int(predicted)] += 1
            count += len(labels)

    tn, fp, fn, tp = (int(value) for value in confusion.ravel())
    accuracy = (tn + tp) / count if count else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = {
        "loss": loss_sum / count if count else None,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": {"labels": ["non_crack", "crack"], "tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "sample_count": count,
    }
    if measure_latency:
        result["inference_total_seconds"] = forward_seconds
        result["inference_ms_per_image"] = (forward_seconds / count * 1000.0) if count else None
    if collect_predictions:
        result["predictions"] = prediction_rows
    return result


def _write_benchmark_report(run_dir: Path, summary: dict[str, Any]) -> None:
    rows = [
        "| Model | Best epoch | Best validation loss | Val accuracy | Val precision | Val recall | Val F1 | Test accuracy | Test precision | Test recall | Test F1 | Test latency (ms/image) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in summary["results"]:
        val = result["best_validation_metrics"]
        test = result["test_metrics"]
        rows.append(
            f"| {result['architecture']} | {result['best_epoch']} | {result['best_validation_loss']:.5f} | "
            f"{val['accuracy']:.4f} | {val['precision']:.4f} | {val['recall']:.4f} | {val['f1_score']:.4f} | "
            f"{test['accuracy']:.4f} | {test['precision']:.4f} | {test['recall']:.4f} | {test['f1_score']:.4f} | "
            f"{test['inference_ms_per_image']:.3f} |"
        )
    run_status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    try:
        started = datetime.fromisoformat(run_status["started_at"])
        completed = datetime.fromisoformat(run_status["completed_at"])
        total_wall_seconds = (completed - started).total_seconds()
    except (KeyError, ValueError):
        total_wall_seconds = None
    lines = [
        "# Crack Sense 1,000-Image Classification Benchmark",
        "",
        f"- Run: `{summary['run_directory']}`",
        f"- Device: {summary['device']}",
        f"- Seed: {summary['seed']}",
        f"- Completed: {run_status.get('completed_at', 'unknown')}",
        f"- Total wall duration: {total_wall_seconds:.1f} seconds" if total_wall_seconds is not None else "- Total wall duration: unavailable",
        f"- Supplied split counts: `{summary['split_counts']}`",
        f"- Configuration: {config['input_size'][0]}×{config['input_size'][1]}, batch {config['batch_size']}, max {config['epochs']} epochs, {config['optimizer']['name']} lr={config['optimizer']['learning_rate']}, {config['loss']}, seed {config['seed']}.",
        "- Model selection: minimum validation loss; all three selection decisions were completed before any test evaluation.",
        "- Test set: one final evaluation per successfully selected checkpoint; never used for tuning.",
        "",
        "## Results",
        "",
        f"Configured selection criterion (minimum validation loss) selects **{min(summary['results'], key=lambda item: item['best_validation_loss'])['architecture']}** as the validation-selected classifier.",
        "",
        *rows,
        "",
        "Validation results are the model-selection evidence. Test metrics are independent final evaluation only.",
        "Confusion matrices are reported as TN, FP, FN, TP for labels non_crack=0 and crack=1.",
        "",
        "## Per-epoch results",
        "",
        "| Model | Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Validation precision | Validation recall | Validation F1 | Peak allocated (GiB) | Peak reserved (GiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in summary["results"]:
        history_path = run_dir / result["architecture"] / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        for epoch in history:
            memory = epoch.get("gpu_memory", {})
            lines.append(
                f"| {result['architecture']} | {epoch['epoch']} | {epoch['train_loss']:.5f} | {epoch['train_accuracy']:.4f} | "
                f"{epoch['validation_loss']:.5f} | {epoch['validation_accuracy']:.4f} | {epoch['validation_precision']:.4f} | "
                f"{epoch['validation_recall']:.4f} | {epoch['validation_f1']:.4f} | "
                f"{memory.get('peak_allocated_gib', float('nan')):.3f} | {memory.get('peak_reserved_gib', float('nan')):.3f} |"
            )
    lines.extend([
        "",
        "## Model details and confusion matrices",
        "",
    ])
    for result in summary["results"]:
        validation_cm = result["best_validation_metrics"]["confusion_matrix"]
        test_cm = result["test_metrics"]["confusion_matrix"]
        max_allocated = max(
            (row.get("gpu_memory", {}).get("peak_allocated_gib", 0.0)
             for row in json.loads((run_dir / result["architecture"] / "training_history.json").read_text(encoding="utf-8"))),
            default=0.0,
        )
        max_reserved = max(
            (row.get("gpu_memory", {}).get("peak_reserved_gib", 0.0)
             for row in json.loads((run_dir / result["architecture"] / "training_history.json").read_text(encoding="utf-8"))),
            default=0.0,
        )
        lines.extend([
            f"### {result['architecture']}",
            "",
            f"- Best checkpoint: epoch {result['best_epoch']} by validation loss ({result['best_validation_loss']:.5f}).",
            f"- Training duration: {result['training_time_seconds']:.1f} seconds; parameters: {result['parameter_count']:,}; parameter size: {result['parameter_size_mb']:.3f} MiB; checkpoint: {result['checkpoint_size_bytes']:,} bytes.",
            f"- Peak epoch GPU memory: {max_allocated:.3f} GiB allocated, {max_reserved:.3f} GiB reserved.",
            f"- Validation confusion matrix: TN={validation_cm['tn']}, FP={validation_cm['fp']}, FN={validation_cm['fn']}, TP={validation_cm['tp']}.",
            f"- Test confusion matrix: TN={test_cm['tn']}, FP={test_cm['fp']}, FN={test_cm['fn']}, TP={test_cm['tp']}.",
            f"- Test loss: {result['test_metrics']['loss']:.5f}; test samples: {result['test_metrics']['sample_count']}; prediction rows: `{result['test_predictions_path']}`.",
            "",
        ])
    lines.extend([
        "Per-epoch histories, model configs, selected checkpoints, final metrics, and per-image test predictions are stored in each model directory.",
        "",
        "## Failures",
        "",
    ])
    if summary.get("model_failures"):
        lines.extend(f"- {item['architecture']}: `{item['error']}`" for item in summary["model_failures"])
    else:
        lines.append("No model failures.")
    report_text = "\n".join(lines) + "\n"
    (run_dir / "benchmark_report.md").write_text(report_text, encoding="utf-8")
    report_copy = PROJECT_ROOT / "reports" / "training" / f"CLASSIFICATION_BENCHMARK_{run_dir.name}_FINAL.md"
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    if report_copy.exists():
        raise FileExistsError(f"Refusing to overwrite prior benchmark report: {report_copy}")
    report_copy.write_text(report_text, encoding="utf-8")


def _new_run_directory(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(exist_ok=False)
    return run_dir


def run_benchmark(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Execute all configured models. This function must only be called after explicit CLI approval."""
    preflight = build_preflight(config_path)
    if not preflight["ready_to_train"]:
        raise RuntimeError("Benchmark blocked: " + "; ".join(preflight["blocking_items"]))

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    torch, _ = _torch_stack()
    if not torch.cuda.is_available():
        raise RuntimeError("Approved benchmark requires CUDA; refusing to fall back to CPU.")
    from torch import nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    from src.classification.dataset import create_pack_dataloaders
    from src.classification.model import get_model
    from src.classification.pack import require_valid_classification_pack

    audit = require_valid_classification_pack(PROJECT_ROOT / config["dataset_pack"])
    loaders, counts = create_pack_dataloaders(
        PROJECT_ROOT / config["dataset_pack"],
        batch_size=int(config["batch_size"]),
        num_workers=int(config.get("num_workers", 0)),
        audit_report=audit,
    )
    expected_loader_counts = {
        "train": int(config["splits"]["train"]),
        "validation": int(config["splits"]["val"]),
        "test": int(config["splits"]["test"]),
    }
    if counts != expected_loader_counts:
        raise RuntimeError(f"Loader counts changed from supplied split: {counts}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(config["seed"])
    run_dir = _new_run_directory(PROJECT_ROOT / config["output_root"])
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "dataset_manifest.sha256").write_text(
        hashlib.sha256(Path(audit["manifest"]).read_bytes()).hexdigest() + "\n", encoding="ascii"
    )
    status_path = run_dir / "run_status.json"
    status: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "split_counts": counts,
        "test_policy": config["test_policy"],
        "completed_models": [],
        "failed_models": [],
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    try:
        from src.classification.augmentation import get_train_transforms

        if get_train_transforms() is None:
            raise RuntimeError("Configured training augmentation is unavailable. Install Albumentations v2 before training.")

        selected_results: list[dict[str, Any]] = []
        model_failures: list[dict[str, str]] = []
        for architecture in config["architectures"]:
            model_dir = run_dir / architecture
            model_dir.mkdir(exist_ok=False)
            model = optimizer = scheduler = None
            try:
                _seed_everything(seed, torch)
                model = get_model(architecture, pretrained=True, num_classes=2).to(device)
                criterion = nn.CrossEntropyLoss()
                optimizer = AdamW(
                    model.parameters(),
                    lr=float(config["optimizer"]["learning_rate"]),
                    weight_decay=float(config["optimizer"]["weight_decay"]),
                )
                epochs = int(config["epochs"])
                scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
                best_val_loss = float("inf")
                best_val_metrics: dict[str, Any] | None = None
                best_epoch = 0
                no_improve = 0
                history: list[dict[str, Any]] = []
                checkpoint_path = model_dir / f"{architecture}_best.pth"
                model_config = {
                    "architecture": architecture,
                    "seed": seed,
                    "pretrained_imagenet": True,
                    "input_size": config["input_size"],
                    "normalization": config["normalization"],
                    "batch_size": config["batch_size"],
                    "optimizer": config["optimizer"],
                    "loss": config["loss"],
                    "selection_metric": config["selection_metric"],
                    "split_counts": counts,
                }
                (model_dir / "config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

                train_started = time.perf_counter()
                for epoch in range(1, epochs + 1):
                    torch.cuda.reset_peak_memory_stats(device)
                    model.train()
                    train_loss_sum = 0.0
                    train_correct = 0
                    train_count = 0
                    for images, labels in loaders["train"]:
                        images = images.to(device, non_blocking=True)
                        labels = labels.to(device, non_blocking=True)
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(images)
                        loss = criterion(logits, labels)
                        loss.backward()
                        optimizer.step()
                        train_loss_sum += float(loss.item()) * len(labels)
                        train_correct += int((logits.argmax(dim=1) == labels).sum().item())
                        train_count += len(labels)
                    scheduler.step()
                    train_loss = train_loss_sum / max(train_count, 1)
                    val_result = _evaluate(model, loaders["validation"], criterion, device, torch)
                    memory = {
                        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
                        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3),
                    }
                    epoch_result = {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "train_accuracy": train_correct / max(train_count, 1),
                        "validation_loss": val_result["loss"],
                        "validation_accuracy": val_result["accuracy"],
                        "validation_precision": val_result["precision"],
                        "validation_recall": val_result["recall"],
                        "validation_f1": val_result["f1_score"],
                        "gpu_memory": memory,
                    }
                    history.append(epoch_result)
                    (model_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                    print(
                        f"{architecture} epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
                        f"val_loss={val_result['loss']:.4f}, val_accuracy={val_result['accuracy']:.4f}, "
                        f"gpu_peak_reserved={memory['peak_reserved_gib']:.3f} GiB",
                        flush=True,
                    )
                    if val_result["loss"] < best_val_loss:
                        best_val_loss = float(val_result["loss"])
                        best_val_metrics = {
                            key: val_result[key]
                            for key in ("loss", "accuracy", "precision", "recall", "f1_score", "confusion_matrix", "sample_count")
                        }
                        best_epoch = epoch
                        no_improve = 0
                        torch.save({
                            "architecture": architecture,
                            "model_state_dict": model.state_dict(),
                            "model_config": model_config,
                            "epoch": epoch,
                            "validation_loss": best_val_loss,
                            "validation_metrics": best_val_metrics,
                        }, checkpoint_path)
                    else:
                        no_improve += 1
                    if no_improve >= int(config["early_stopping_patience"]):
                        break

                train_seconds = time.perf_counter() - train_started
                params = sum(param.numel() for param in model.parameters())
                selected = {
                    "architecture": architecture,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val_loss,
                    "best_validation_metrics": best_val_metrics,
                    "training_time_seconds": round(train_seconds, 3),
                    "parameter_count": int(params),
                    "parameter_size_mb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2), 3),
                    "checkpoint_size_bytes": checkpoint_path.stat().st_size,
                    "checkpoint_path": str(checkpoint_path.relative_to(PROJECT_ROOT)),
                    "model_directory": str(model_dir.relative_to(PROJECT_ROOT)),
                }
                (model_dir / "validation_selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
                selected_results.append(selected)
                status["completed_models"].append(architecture)
            except Exception as model_exc:
                failure = {"architecture": architecture, "error": f"{type(model_exc).__name__}: {model_exc}"}
                model_failures.append(failure)
                status["failed_models"].append(failure)
                print(f"{architecture} FAILED: {failure['error']}", flush=True)
            finally:
                del model, optimizer, scheduler
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

        # All validation-based checkpoint selection decisions are now complete.
        # Only from this point onward is the held-out test loader iterated.
        all_results: list[dict[str, Any]] = []
        for selected in selected_results:
            architecture = selected["architecture"]
            model_dir = run_dir / architecture
            checkpoint_path = PROJECT_ROOT / selected["checkpoint_path"]
            model = get_model(architecture, pretrained=False, num_classes=2).to(device)
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])
            criterion = nn.CrossEntropyLoss()
            test_result = _evaluate(
                model, loaders["test"], criterion, device, torch,
                measure_latency=True, collect_predictions=True,
            )
            prediction_rows = test_result.pop("predictions")
            prediction_path = model_dir / "test_predictions.csv"
            import csv
            with prediction_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=[
                    "image_path", "true_label", "predicted_label", "probability_non_crack", "probability_crack"
                ])
                writer.writeheader()
                writer.writerows(prediction_rows)
            result = {**selected, "test_metrics": test_result, "test_predictions_path": str(prediction_path.relative_to(PROJECT_ROOT))}
            (model_dir / "final_test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            all_results.append(result)
            del model
            torch.cuda.empty_cache()

        summary = {
            "experiment_name": config["experiment_name"],
            "run_directory": str(run_dir),
            "device": str(device),
            "seed": seed,
            "split_counts": counts,
            "results": all_results,
            "model_failures": model_failures,
            "validation_model_selection_complete_before_test": True,
            "test_set_use": "held-out final evaluation only after validation-based checkpoint selection was completed for every model",
        }
        (run_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        status.update({
            "status": "complete" if not model_failures else "complete_with_failures",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "test_evaluation_started_after_all_model_selection": True,
        })
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        _write_benchmark_report(run_dir, summary)
        return summary
    except BaseException as exc:
        status.update({
            "status": "interrupted_or_failed",
            "failed_at": datetime.now().isoformat(timespec="seconds"),
            "error": f"{type(exc).__name__}: {exc}",
        })
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Manifest-preserving SDNET 1,000-image benchmark.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--execute", action="store_true", help="Explicitly start training and final test evaluation.")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(build_preflight(args.config), indent=2))
        print("Preflight only. No model was instantiated and no training was started.")
        return
    summary = run_benchmark(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
