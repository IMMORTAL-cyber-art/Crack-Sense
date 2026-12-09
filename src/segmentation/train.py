"""
Dataset, training, and evaluation pipeline for CrackUNet pixel-level segmentation.

Expects paired concrete images and binary pixel-level ground-truth masks:
  <data_dir>/images/<name>.(jpg|png|...)
  <data_dir>/masks/<name>.(png|tif|...)

Supports group-aware 70/15/15 splitting so patches from the same source photo
stay in the same split to avoid data leakage.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from src.config import load_settings, resolve_project_path
from src.imaging.loader import SUPPORTED_EXTENSIONS, letterbox_resize
from src.segmentation.metrics import compute_segmentation_metrics
from src.segmentation.unet import CrackUNet


def discover_segmentation_pairs(
    data_dir: str | Path,
    images_subdir: str = "images",
    masks_subdir: str = "masks",
) -> list[dict[str, Any]]:
    """Pair concrete surface images with matching binary ground-truth mask files."""
    root = Path(data_dir)
    img_dir = root / images_subdir
    mask_dir = root / masks_subdir
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Segmentation dataset requires '{images_subdir}/' and '{masks_subdir}/' inside {root}."
        )

    mask_by_stem = {
        p.stem: p
        for p in sorted(mask_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    }

    pairs: list[dict[str, Any]] = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            mask_path = mask_by_stem.get(img_path.stem)
            if mask_path is None:
                continue
            group_id = img_path.stem.split("_patch")[0].split("-")[0]
            pairs.append({
                "image_path": img_path,
                "mask_path": mask_path,
                "group_id": group_id,
            })

    if not pairs:
        raise ValueError(f"No matching image/mask pairs found in {root}.")
    return pairs


def split_segmentation_pairs(
    pairs: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Group-aware split keeping patches from the same source group in the same split."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pairs:
        groups[str(item.get("group_id", item["image_path"].stem))].append(item)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    total = len(pairs)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for gk in group_keys:
        if len(splits["train"]) < target_train:
            splits["train"].extend(groups[gk])
        elif len(splits["validation"]) < target_val:
            splits["validation"].extend(groups[gk])
        else:
            splits["test"].extend(groups[gk])

    return splits


def discover_supplied_split_pairs(
    data_dir: str | Path,
    ambiguous_csv: str | Path | None = None,
    exclude_unreviewed: bool = True,
    inspect_test_content: bool = True,
    include_test: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Read existing split folders verbatim; never repartitions supplied data.

    Unresolved image/mask contradictions are excluded from all splits by default.
    ``data_dir`` may name fresh_concrete or its parent segmentation directory.
    """
    root = Path(data_dir)
    if not (root / "images").is_dir() and (root / "fresh_concrete").is_dir():
        root = root / "fresh_concrete"
    required = {"train": "train", "validation": "val"}
    if include_test:
        required["test"] = "test"
    unresolved: set[tuple[str, str]] = set()
    reviewed: set[tuple[str, str]] = set()
    if ambiguous_csv is None:
        candidates = [
            root.parents[3] / "reports" / "dataset" / "segmentation_ambiguous_pairs.csv",
            root.parents[1] / "segmentation_ambiguous_pairs.csv",
            root.parents[2] / "segmentation_ambiguous_pairs.csv",
        ]
        ambiguous_csv = next((p for p in candidates if p.is_file()), None)
    if ambiguous_csv is not None and Path(ambiguous_csv).is_file():
        with Path(ambiguous_csv).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                status = row.get("review_status", "unreviewed")
                key = (row["split"], Path(row["image_filename"]).stem)
                if status in {"confirmed_crack", "confirmed_background"}:
                    reviewed.add(key)
                else:
                    unresolved.add(key)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    image_hash_splits: dict[str, str] = {}
    for split_name, folder in required.items():
        img_dir, mask_dir = root / "images" / folder, root / "masks" / folder
        if not img_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"Supplied split requires {img_dir} and {mask_dir}")
        images = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS}
        masks = {p.stem: p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS}
        missing_masks, missing_images = images.keys() - masks.keys(), masks.keys() - images.keys()
        if missing_masks or missing_images:
            raise ValueError(f"Unpaired files in {folder}: missing masks={sorted(missing_masks)[:5]}, missing images={sorted(missing_images)[:5]}")
        for stem, image_path in sorted(images.items()):
            mask_path = masks[stem]
            unresolved_pair = (folder, stem) in unresolved
            if split_name == "test" and not inspect_test_content:
                # Preserve test paths/counts without opening their image or mask before final evaluation.
                if unresolved_pair and exclude_unreviewed:
                    continue
                splits[split_name].append({"image_path": image_path, "mask_path": mask_path, "group_id": stem})
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None:
                raise ValueError(f"Unreadable supplied pair: {image_path} / {mask_path}")
            if image.shape[:2] != mask.shape[:2]:
                raise ValueError(f"Image/mask dimensions differ: {image_path} {image.shape[:2]} vs {mask_path} {mask.shape[:2]}")
            values = set(map(int, np.unique(mask)))
            binary_values = values.issubset({0, 1}) or values.issubset({0, 255})
            if mask.ndim != 2 or not binary_values:
                raise ValueError(f"Mask must be single-channel binary with values 0/1 or 0/255: {mask_path}")
            named_crack = image_path.name.lower().startswith("crack_")
            if not (named_crack or image_path.name.lower().startswith("non_crack_")):
                raise ValueError(f"Unrecognized segmentation filename label: {image_path.name}")
            positive = bool(np.any(mask > 0))
            mismatch = positive != named_crack
            reviewed_pair = (folder, stem) in reviewed
            if mismatch and not (unresolved_pair or reviewed_pair):
                raise ValueError(f"Unreviewed filename/mask mismatch is missing from review CSV: {image_path.name}")
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in image_hash_splits:
                raise ValueError(f"Duplicate image within/across supplied splits: {image_path}; first split={image_hash_splits[digest]}")
            image_hash_splits[digest] = split_name
            if unresolved_pair and not exclude_unreviewed:
                raise ValueError(f"Unresolved pair cannot be included: {image_path.name}")
            if exclude_unreviewed and unresolved_pair:
                continue
            splits[split_name].append({"image_path": image_path, "mask_path": mask_path, "group_id": stem})
    if not splits["train"] or not splits["validation"] or (include_test and not splits["test"]):
        raise ValueError("A required supplied split is empty after excluding unresolved pairs")
    return splits


class CrackSegmentationDataset(Dataset):
    """PyTorch Dataset returning geometry-preserved normalized RGB images and binary float masks."""

    def __init__(
        self,
        pairs: list[dict[str, Any]],
        input_size: tuple[int, int] = (256, 256),
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] = (0.229, 0.224, 0.225),
        augment: bool = False,
        preserve_aspect_ratio: bool = True,
    ):
        self.pairs = pairs
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.augment = augment
        self.preserve_aspect_ratio = preserve_aspect_ratio

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.pairs[idx]
        bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(rec["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            raise RuntimeError(f"Unreadable image/mask pair: {rec}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.preserve_aspect_ratio:
            rgb_p, t_info = letterbox_resize(rgb, self.input_size, pad_value=0)
            mask_resized = cv2.resize(
                (mask > 0).astype(np.uint8),
                (t_info["new_width"], t_info["new_height"]),
                interpolation=cv2.INTER_NEAREST,
            )
            mask_p = cv2.copyMakeBorder(
                mask_resized,
                t_info["pad_top"],
                t_info["pad_bottom"],
                t_info["pad_left"],
                t_info["pad_right"],
                borderType=cv2.BORDER_CONSTANT,
                value=0,
            )
        else:
            rgb_p = cv2.resize(rgb, (self.input_size[1], self.input_size[0]), interpolation=cv2.INTER_AREA)
            mask_p = cv2.resize((mask > 0).astype(np.uint8), (self.input_size[1], self.input_size[0]), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                rgb_p = np.fliplr(rgb_p).copy()
                mask_p = np.fliplr(mask_p).copy()
            if random.random() < 0.5:
                rgb_p = np.flipud(rgb_p).copy()
                mask_p = np.flipud(mask_p).copy()

        norm = (rgb_p.astype(np.float32) / 255.0 - self.mean) / self.std
        img_tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy())
        mask_tensor = torch.from_numpy(mask_p.astype(np.float32)).unsqueeze(0)
        return img_tensor, mask_tensor


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Combined Binary Cross-Entropy + Soft Dice loss for imbalanced crack pixels."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_loss = 1.0 - ((2.0 * intersection + eps) / (union + eps)).mean()
    return 0.5 * bce + 0.5 * dice_loss


def evaluate_unet_loader(
    model: CrackUNet,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Evaluate U-Net across a DataLoader and aggregate IoU, Dice, precision, recall, and loss."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    tp = fp = fn = tn = 0
    infer_seconds = 0.0

    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            t0 = time.perf_counter()
            logits = model(images)
            infer_seconds += time.perf_counter() - t0
            loss = bce_dice_loss(logits, masks)
            total_loss += float(loss.item()) * images.size(0)
            n_samples += images.size(0)

            preds = (torch.sigmoid(logits) >= threshold).cpu().numpy().astype(np.uint8)
            trues = (masks >= 0.5).cpu().numpy().astype(np.uint8)
            m = compute_segmentation_metrics(preds, trues)
            tp += int(m["tp"])
            fp += int(m["fp"])
            fn += int(m["fn"])
            tn += int(m["tn"])

    eps = 1e-7
    iou = float((tp + eps) / (tp + fp + fn + eps)) if (tp + fp + fn) > 0 else 1.0
    dice = float((2 * tp + eps) / (2 * tp + fp + fn + eps)) if (2 * tp + fp + fn) > 0 else 1.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    accuracy = float((tp + tn) / max(tp + tn + fp + fn, 1))

    return {
        "loss": round(total_loss / max(n_samples, 1), 6),
        "iou": round(iou, 6),
        "dice": round(dice, 6),
        "pixel_precision": round(precision, 6),
        "pixel_recall": round(recall, 6),
        "pixel_accuracy": round(accuracy, 6),
        "inference_ms_per_image": round((infer_seconds / max(n_samples, 1)) * 1000.0, 4),
    }


def train_unet(
    data_dir: str | Path,
    output_checkpoint: str | Path | None = None,
    epochs: int = 20,
    batch_size: int = 2,
    lr: float = 3e-4,
    seed: int = 42,
    model_version: str = "CrackUNet-v1",
    ambiguous_csv: str | Path | None = None,
    preserve_supplied_splits: bool = True,
    patience: int = 5,
    min_delta: float = 0.001,
    experiment_dir: str | Path | None = None,
    cpu_threads: int = 8,
    input_size: tuple[int, int] | None = None,
    evaluate_test: bool = True,
    include_test: bool | None = None,
) -> dict[str, Any]:
    """Train CrackUNet on a pixel-annotated dataset and save the best validation Dice checkpoint."""
    if epochs < 1 or batch_size < 1 or patience < 1 or min_delta < 0 or cpu_threads < 1:
        raise ValueError("epochs, batch_size, patience and cpu_threads must be positive; min_delta cannot be negative")
    settings = load_settings()
    unet_cfg = settings["unet"]
    exp_dir = Path(experiment_dir) if experiment_dir else resolve_project_path("outputs/fresh_concrete_unet_v1")
    ckpt_dest = Path(output_checkpoint) if output_checkpoint else resolve_project_path("outputs/checkpoints/unet_fresh_concrete_v1_best.pth")
    if ckpt_dest.exists():
        raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {ckpt_dest}")
    history_path = exp_dir / "training_history.json"
    config_path = exp_dir / "experiment_config.json"
    ckpt_dest.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cpu_threads)

    root = Path(data_dir)
    has_supplied = (root / "images" / "train").is_dir() or (root / "fresh_concrete" / "images" / "train").is_dir()
    if has_supplied:
        if not preserve_supplied_splits:
            raise ValueError("Random repartition of supplied dataset splits requires explicit approval and is disabled.")
        scan_test_split = evaluate_test if include_test is None else bool(include_test)
        splits = discover_supplied_split_pairs(
            data_dir,
            ambiguous_csv=ambiguous_csv,
            exclude_unreviewed=True,
            inspect_test_content=False,
            include_test=scan_test_split,
        )
    else:
        # Backward compatibility for the legacy flat-layout dataset only.
        pairs = discover_segmentation_pairs(data_dir)
        splits = split_segmentation_pairs(pairs, seed=seed)

    input_size = tuple(input_size or unet_cfg["input_size"])
    if len(input_size) != 2 or min(map(int, input_size)) <= 0:
        raise ValueError(f"input_size must contain two positive dimensions, got {input_size}")
    input_size = tuple(map(int, input_size))
    mean = tuple(unet_cfg["mean"])
    std = tuple(unet_cfg["std"])
    preserve_ar = bool(unet_cfg.get("preserve_aspect_ratio", True))
    threshold = float(unet_cfg.get("mask_threshold", 0.5))

    train_ds = CrackSegmentationDataset(splits["train"], input_size, mean, std, augment=True, preserve_aspect_ratio=preserve_ar)
    val_ds = CrackSegmentationDataset(splits["validation"] or splits["train"], input_size, mean, std, augment=False, preserve_aspect_ratio=preserve_ar)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrackUNet(
        in_channels=int(unet_cfg["in_channels"]),
        out_channels=int(unet_cfg["out_channels"]),
        features=tuple(unet_cfg["features"]),
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    training_config = {
        "model": "CrackUNet",
        "model_version": model_version,
        "architecture": {"in_channels": int(unet_cfg["in_channels"]), "out_channels": int(unet_cfg["out_channels"]), "features": list(unet_cfg["features"])},
        "input_size": list(input_size),
        "normalization": {"mean": list(mean), "std": list(std)},
        "preserve_aspect_ratio": preserve_ar,
        "pad_value": int(unet_cfg.get("pad_value", 0)),
        "mask_threshold": threshold,
        "mask_binarization": "pixel > 0 to binary {0,1}; nearest-neighbor resize",
        "loss": {"name": "0.5 * BCEWithLogits + 0.5 * SoftDice", "bce_weight": 0.5, "dice_weight": 0.5},
        "optimizer": {"name": "AdamW", "learning_rate": lr, "weight_decay": 1e-4},
        "scheduler": {"name": "CosineAnnealingLR", "t_max_epochs": max(epochs, 1)},
        "epochs_max": epochs,
        "batch_size": batch_size,
        "cpu_threads": cpu_threads,
        "early_stopping": {"monitor": "validation_dice", "patience": patience, "min_delta": min_delta},
        "seed": seed,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "evaluate_test_after_training": bool(evaluate_test),
        "include_test_split_in_run": bool("test" in splits and len(splits["test"]) > 0),
        "test_policy": "Test samples are not instantiated or evaluated for this run." if not evaluate_test else "Test loader is created and evaluated only after training/early stopping completes.",
        "checkpoint_path": str(ckpt_dest),
        "history_path": str(history_path),
    }
    exp_dir.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    best_dice = -1.0
    history = []
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_train = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = bce_dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * images.size(0)
            n_train += images.size(0)
        scheduler.step()

        val_metrics = evaluate_unet_loader(model, val_loader, device, threshold=threshold)
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss / max(n_train, 1), 6),
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_dice": val_metrics["dice"],
            "val_pixel_precision": val_metrics["pixel_precision"],
            "val_pixel_recall": val_metrics["pixel_recall"],
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
        })

        if val_metrics["dice"] > best_dice + min_delta:
            best_dice = val_metrics["dice"]
            epochs_without_improvement = 0
            torch.save({
                "architecture": "crack_unet",
                "model_version": model_version,
                "model_state_dict": model.state_dict(),
                "in_channels": int(unet_cfg["in_channels"]),
                "out_channels": int(unet_cfg["out_channels"]),
                "features": list(unet_cfg["features"]),
                "input_size": list(input_size),
                "normalization": {"mean": list(mean), "std": list(std)},
                "preserve_aspect_ratio": preserve_ar,
                "pad_value": int(unet_cfg.get("pad_value", 0)),
                "mask_threshold": threshold,
                "seed": seed,
                "training_config": training_config,
                "epoch": epoch,
                "val_iou": val_metrics["iou"],
                "val_dice": val_metrics["dice"],
            }, ckpt_dest)
        else:
            epochs_without_improvement += 1
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        if epochs_without_improvement >= patience:
            break

    test_metrics = None
    if evaluate_test:
        # Test samples are first instantiated after model selection is complete.
        test_ds = CrackSegmentationDataset(splits["test"], input_size, mean, std, augment=False, preserve_aspect_ratio=preserve_ar)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        ckpt = torch.load(ckpt_dest, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = evaluate_unet_loader(model, test_loader, device, threshold=threshold)

    report = {
        "model_version": model_version,
        "checkpoint_path": str(ckpt_dest),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "seed": seed,
        "training_config": training_config,
        "config_path": str(config_path),
        "history_path": str(history_path),
        "stopped_early": len(history) < epochs,
        "best_val_dice": best_dice,
        "test_metrics": test_metrics,
        "history": history,
    }
    report_path = exp_dir / "training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
