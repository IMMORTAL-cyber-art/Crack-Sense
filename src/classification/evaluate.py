# =============================================================================
# src/classification/evaluate.py
#
# Purpose:
#   Evaluation module for trained CrackSense classification models on the
#   isolated test set.
#
# Metrics Evaluated:
#   - Overall Accuracy
#   - Precision, Recall, and F1-Score (per class and macro/weighted)
#   - Confusion Matrix (TP, TN, FP, FN counts)
#   - Safety Audit: Detailed analysis of False Negatives (cracks missed by model)
#   - Multi-model comparison across ResNet-50, MobileNetV2 and EfficientNet-B0
# =============================================================================

from pathlib import Path
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.classification.model import get_model
from src.classification.dataset import (
    create_dataloaders,
    DEFAULT_DATA_DIR,
    CLASS_TO_LABEL
)


def load_checkpoint_for_eval(checkpoint_path: str | Path, device: torch.device):
    """Load model architecture and weights with safe cross-platform device mapping."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt.get("architecture", "resnet50")

    model = get_model(arch, pretrained=False, num_classes=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, arch, ckpt


def evaluate_test_set(
    checkpoint_path: str | Path,
    data_dir: str = DEFAULT_DATA_DIR,
    output_dir: str = "outputs",
    batch_size: int = 32
) -> dict:
    """
    Run evaluation strictly on the isolated test split (15% = 6,000 images).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[CrackSense Evaluation] Loading checkpoint: {checkpoint_path}")
    model, arch, _ = load_checkpoint_for_eval(checkpoint_path, device)

    loaders, summary, _, _ = create_dataloaders(data_dir=data_dir, batch_size=batch_size)
    test_loader = loaders["test"]
    print(f"[CrackSense Evaluation] Evaluating on isolated test set: {summary['test']} images.")

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="binary")
    rec = recall_score(y_true, y_pred, average="binary")
    f1 = f1_score(y_true, y_pred, average="binary")
    cm = confusion_matrix(y_true, y_pred)

    # Confusion matrix extraction:
    # 0 = Negative (Non-cracked), 1 = Positive (Cracked)
    tn, fp, fn, tp = cm.ravel()

    report = {
        "architecture": arch,
        "test_total": len(y_true),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "safety_audit": {
            "missed_cracks_count": int(fn),
            "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        }
    }

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save metrics JSON
    metrics_path = Path(output_dir) / f"{arch}_test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Plot & save Confusion Matrix heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-cracked", "Cracked"],
        yticklabels=["Non-cracked", "Cracked"]
    )
    plt.title(f"Test Confusion Matrix — {arch.upper()}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = Path(output_dir) / f"{arch}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print(f"[CrackSense Evaluation] Complete. Results saved to {output_dir}")
    print(f"  Accuracy:  {acc*100:.2f}%")
    print(f"  Recall:    {rec*100:.2f}% (Missed cracks FN: {fn})")
    print(f"  F1-Score:  {f1*100:.2f}%")

    return report
