# =============================================================================
# src/classification/evaluate_mobilenetv2.py
#
# Purpose:
#   Independent evaluation script for the trained MobileNetV2 model on the
#   held-out 6,000-image METU test split.
#
# Outputs:
#   - outputs/mobilenetv2_test_metrics.json
#   - outputs/mobilenetv2_confusion_matrix.png
# =============================================================================

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.dataset import DEFAULT_DATA_DIR, create_dataloaders
from src.classification.model import get_mobilenetv2


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve target torch.device safely for Colab GPU or Windows CPU."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_mobilenetv2_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    """
    Safely load MobileNetV2 checkpoint using weights_only=True and map_location.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"MobileNetV2 checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)

    arch = checkpoint.get("architecture", "mobilenetv2")
    if arch.lower().replace("-", "").replace("_", "") != "mobilenetv2":
        raise ValueError(f"Expected mobilenetv2 checkpoint, but found architecture='{arch}'.")

    model = get_mobilenetv2(pretrained=False, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def evaluate_mobilenetv2(
    checkpoint_path: str | Path = PROJECT_ROOT / "models" / "mobilenetv2_best.pth",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_path: str | Path = PROJECT_ROOT / "datasets" / "metu_split_manifest.json",
    output_dir: str | Path = PROJECT_ROOT / "outputs",
    batch_size: int = 64,
    num_workers: int | None = None,
    device_arg: str = "auto",
) -> dict:
    """
    Evaluate MobileNetV2 strictly on the isolated 6,000-image test split.
    Measures classification metrics, confusion matrix, and inference timing.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )
    except ImportError as exc:
        raise ImportError(
            "evaluate_mobilenetv2 requires scikit-learn, matplotlib, and seaborn. "
            "On Google Colab these are pre-installed; locally install them before running full evaluation."
        ) from exc

    device = resolve_device(device_arg)
    if num_workers is None:
        num_workers = 2 if os.name != "nt" else 0

    print("=" * 70)
    print("CrackSense — MobileNetV2 Held-Out Test Evaluation")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {checkpoint_path}")
    print(f"  Manifest   : {manifest_path}")
    print("=" * 70)

    model, checkpoint = load_mobilenetv2_checkpoint(checkpoint_path, device)
    class_mapping = checkpoint.get("class_mapping", {"Negative": 0, "Positive": 1})

    loaders, summary, _, _ = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        manifest_path=manifest_path,
    )
    test_loader = loaders["test"]
    print(f"[CrackSense] Evaluating strictly on test split: {summary['test']} images.")

    all_preds = []
    all_labels = []
    forward_time_seconds = 0.0

    loop_start = time.perf_counter()
    with torch.inference_mode():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            outputs = model(inputs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            forward_time_seconds += time.perf_counter() - t0

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    total_eval_seconds = time.perf_counter() - loop_start

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    total_images = len(y_true)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    target_names = ["Negative", "Positive"]
    cls_report_dict = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=target_names, output_dict=True, zero_division=0
    )
    cls_report_text = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=target_names, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    avg_forward_ms = (forward_time_seconds / total_images) * 1000.0 if total_images > 0 else 0.0
    avg_end_to_end_ms = (total_eval_seconds / total_images) * 1000.0 if total_images > 0 else 0.0

    metrics = {
        "architecture": "mobilenetv2",
        "device": str(device),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "class_mapping": class_mapping,
        "test_total_images": total_images,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": {
            "labels": target_names,
            "matrix": cm.tolist(),
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        },
        "safety_audit": {
            "false_positives_count": fp,
            "false_negatives_count": fn,
            "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        },
        "inference_timing": {
            "total_forward_inference_seconds": round(forward_time_seconds, 4),
            "avg_forward_inference_ms_per_image": round(avg_forward_ms, 4),
            "total_eval_loop_seconds": round(total_eval_seconds, 4),
            "avg_eval_loop_ms_per_image": round(avg_end_to_end_ms, 4),
        },
        "classification_report": cls_report_dict,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "mobilenetv2_test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_path = output_dir / "mobilenetv2_confusion_matrix.png"
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-cracked (0)", "Cracked (1)"],
        yticklabels=["Non-cracked (0)", "Cracked (1)"],
    )
    plt.title("Test Confusion Matrix — MobileNetV2")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print("\n[CrackSense] MobileNetV2 Test Results:")
    print(f"  Accuracy         : {acc * 100:.2f}%")
    print(f"  Precision        : {prec * 100:.2f}%")
    print(f"  Recall           : {rec * 100:.2f}%")
    print(f"  F1-Score         : {f1 * 100:.2f}%")
    print(f"  False Positives  : {fp}")
    print(f"  False Negatives  : {fn}")
    print(f"  Forward Inference: {forward_time_seconds:.4f}s total ({avg_forward_ms:.4f} ms/image)")
    print(f"  Total Eval Loop  : {total_eval_seconds:.4f}s total ({avg_end_to_end_ms:.4f} ms/image)")
    print("\nClassification Report:\n" + cls_report_text)
    print(f"[CrackSense] Saved metrics to: {metrics_path}")
    print(f"[CrackSense] Saved confusion matrix to: {cm_path}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MobileNetV2 on METU CrackSense test split.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "models" / "mobilenetv2_best.pth"),
        help="Path to trained MobileNetV2 checkpoint.",
    )
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Path to METU_Complete root folder.")
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=str(PROJECT_ROOT / "datasets" / "metu_split_manifest.json"),
        help="Path to verified split manifest JSON.",
    )
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs"), help="Output directory.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for test evaluation.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device to run evaluation on.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_mobilenetv2(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        manifest_path=args.manifest_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_arg=args.device,
    )
