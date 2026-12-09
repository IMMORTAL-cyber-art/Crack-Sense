"""Segmentation evaluation metrics: IoU, Dice, pixel precision, recall, and accuracy."""

from __future__ import annotations

import numpy as np


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    eps: float = 1e-7,
) -> dict[str, float]:
    """
    Compute pixel-level binary segmentation metrics between predicted and ground-truth masks.
    """
    pred = (pred_mask > 0).astype(np.uint8).ravel()
    true = (true_mask > 0).astype(np.uint8).ravel()
    if pred.shape != true.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred_mask.shape}, true={true_mask.shape}")

    tp = int(np.sum((pred == 1) & (true == 1)))
    fp = int(np.sum((pred == 1) & (true == 0)))
    fn = int(np.sum((pred == 0) & (true == 1)))
    tn = int(np.sum((pred == 0) & (true == 0)))

    iou = float((tp + eps) / (tp + fp + fn + eps)) if (tp + fp + fn) > 0 else 1.0
    dice = float((2 * tp + eps) / (2 * tp + fp + fn + eps)) if (2 * tp + fp + fn) > 0 else 1.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    accuracy = float((tp + tn) / max(tp + tn + fp + fn, 1))

    return {
        "iou": round(iou, 6),
        "dice": round(dice, 6),
        "pixel_precision": round(precision, 6),
        "pixel_recall": round(recall, 6),
        "pixel_accuracy": round(accuracy, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
