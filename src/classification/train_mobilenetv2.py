# =============================================================================
# src/classification/train_mobilenetv2.py
#
# Purpose:
#   Train MobileNetV2 for binary concrete crack classification (Negative=0,
#   Positive=1) using transfer learning on the verified METU dataset split.
#
# Key Guarantees:
#   - Reuses get_mobilenetv2() from src/classification/model.py.
#   - Reuses create_dataloaders() and datasets/metu_split_manifest.json
#     (28,000 train / 6,000 validation / 6,000 test; zero cross-split leakage).
#   - Saves best checkpoint to models/mobilenetv2_best.pth using only
#     weights_only=True-compatible types for safe Windows CPU inference.
#   - Saves epoch-by-epoch history to outputs/mobilenetv2_history.json.
# =============================================================================

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.dataset import (
    CLASS_TO_LABEL,
    DEFAULT_DATA_DIR,
    IMAGE_SIZE,
    MEAN,
    STD,
    create_dataloaders,
)
from src.classification.model import get_mobilenetv2


def set_reproducibility_seeds(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(outputs, dim=1)
        correct += torch.sum(preds == labels).item()
        total += batch_size

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[float, float]:
    """Evaluate the model on the validation split and return (loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast(device_type="cuda"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            preds = torch.argmax(outputs, dim=1)
            correct += torch.sum(preds == labels).item()
            total += batch_size

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def build_checkpoint(
    model: nn.Module,
    epoch: int,
    val_loss: float,
    val_acc: float,
    seed: int,
) -> dict:
    """
    Build a weights_only=True compatible checkpoint dictionary.
    Uses only Python primitives, lists, dicts, and model state_dict tensors.
    All validation metrics correspond to the exact saved epoch.
    """
    class_mapping = {"Negative": int(CLASS_TO_LABEL["Negative"]), "Positive": int(CLASS_TO_LABEL["Positive"])}
    return {
        "architecture": "mobilenetv2",
        "checkpoint_selection_metric": "val_loss",
        "epoch": int(epoch),
        "saved_epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "saved_val_loss": float(val_loss),
        "saved_val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_acc),
        "best_val_accuracy": float(val_acc),
        "class_mapping": class_mapping,
        "class_to_label": class_mapping,
        "image_size": [int(IMAGE_SIZE[0]), int(IMAGE_SIZE[1])],
        "normalization": {
            "mean": [float(x) for x in MEAN.tolist()],
            "std": [float(x) for x in STD.tolist()],
        },
        "seed": int(seed),
    }


def save_checkpoint_atomic(checkpoint: dict, destination: Path) -> None:
    """
    Save checkpoint safely to a temporary file in the same directory,
    then atomically replace the destination file.
    """
    tmp_path = destination.with_suffix(".pth.tmp")
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def verify_dataloader_transforms(loaders: dict) -> None:
    """
    Ensure training augmentation is active and validation/test remain deterministic.
    Refuses to silently proceed if training augmentation failed to load.
    """
    train_transform = loaders["train"].dataset.transform
    val_transform = loaders["validation"].dataset.transform
    test_transform = loaders["test"].dataset.transform

    if train_transform is None:
        raise RuntimeError(
            "Training augmentation is not active (loaders['train'].dataset.transform is None). "
            "Ensure albumentations >= 2.0.4 is installed so training does not run unaugmented silently."
        )
    if val_transform is not None or test_transform is not None:
        raise RuntimeError(
            "Validation and test transforms must be None to keep evaluation deterministic."
        )


def train_mobilenetv2(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_path: str | Path = PROJECT_ROOT / "datasets" / "metu_split_manifest.json",
    output_dir: str | Path = PROJECT_ROOT / "models",
    logs_dir: str | Path = PROJECT_ROOT / "outputs",
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    patience: int = 5,
    num_workers: int | None = None,
    seed: int = 42,
    use_amp: bool = True,
    pretrained: bool = True,
    overwrite: bool = False,
) -> dict:
    """Train MobileNetV2 using the verified manifest split and save best checkpoint."""
    set_reproducibility_seeds(seed)

    output_dir = Path(output_dir)
    logs_dir = Path(logs_dir)
    best_checkpoint_path = output_dir / "mobilenetv2_best.pth"
    history_path = logs_dir / "mobilenetv2_history.json"

    if not overwrite:
        existing_outputs = [p for p in (best_checkpoint_path, history_path) if p.exists()]
        if existing_outputs:
            joined = ", ".join(str(p) for p in existing_outputs)
            raise FileExistsError(
                f"Existing MobileNetV2 output file(s) found: {joined}. "
                "Pass --overwrite (or overwrite=True) to explicitly replace them."
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    if num_workers is None:
        num_workers = 2 if os.name != "nt" else 0

    print("=" * 70)
    print("CrackSense — MobileNetV2 Transfer Learning")
    print(f"  Device      : {device}")
    print(f"  Mixed AMP   : {amp_enabled}")
    print(f"  Epochs      : {epochs} (early stopping patience={patience})")
    print(f"  Batch Size  : {batch_size} | LR: {lr} | Seed: {seed}")
    print(f"  Overwrite   : {overwrite}")
    print(f"  Manifest    : {manifest_path}")
    print("=" * 70)

    # Load verified splits (28,000 train / 6,000 val / 6,000 test)
    loaders, summary, _, dup_report = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        manifest_path=manifest_path,
    )
    verify_dataloader_transforms(loaders)
    print(
        f"[CrackSense] Splits Ready — Train: {summary['train']}, "
        f"Validation: {summary['validation']}, Test: {summary['test']} "
        f"(Cross-split leakage: {dup_report['cross_split_leakage']})"
    )

    # Instantiate MobileNetV2 from shared model registry
    model = get_mobilenetv2(pretrained=pretrained, num_classes=2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "architecture": "mobilenetv2",
        "checkpoint_selection_metric": "val_loss",
        "seed": seed,
        "batch_size": batch_size,
        "lr": lr,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_loss": None,
        "val_accuracy_at_best_epoch": None,
    }

    best_val_loss = float("inf")
    patience_counter = 0
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_loss, t_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, scaler=scaler, use_amp=amp_enabled
        )
        v_loss, v_acc = validate_one_epoch(
            model, loaders["validation"], criterion, device, use_amp=amp_enabled
        )
        scheduler.step()

        history["train_loss"].append(float(t_loss))
        history["train_acc"].append(float(t_acc))
        history["val_loss"].append(float(v_loss))
        history["val_acc"].append(float(v_acc))

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {t_loss:.4f} | Train Acc: {t_acc * 100:.2f}% | "
            f"Val Loss: {v_loss:.4f} | Val Acc: {v_acc * 100:.2f}%"
        )

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            patience_counter = 0

            history["best_epoch"] = epoch
            history["best_val_loss"] = float(best_val_loss)
            history["val_accuracy_at_best_epoch"] = float(v_acc)

            checkpoint = build_checkpoint(
                model=model,
                epoch=epoch,
                val_loss=v_loss,
                val_acc=v_acc,
                seed=seed,
            )
            save_checkpoint_atomic(checkpoint, best_checkpoint_path)
            print(f"  --> Saved best checkpoint: {best_checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[CrackSense] Early stopping triggered at epoch {epoch}.")
                break

    elapsed_min = (time.perf_counter() - start_time) / 60.0
    history["training_time_minutes"] = round(elapsed_min, 2)

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"[CrackSense] Training finished in {elapsed_min:.2f} min.")
    print(f"[CrackSense] History saved to: {history_path}")
    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on METU CrackSense dataset.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Path to METU_Complete root folder.")
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=str(PROJECT_ROOT / "datasets" / "metu_split_manifest.json"),
        help="Path to verified split manifest JSON.",
    )
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "models"), help="Checkpoint directory.")
    parser.add_argument("--logs-dir", type=str, default=str(PROJECT_ROOT / "outputs"), help="History log directory.")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training and validation.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate for AdamW.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience in epochs.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--no-pretrained", action="store_true", help="Initialize without ImageNet weights.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing mobilenetv2_best.pth checkpoint.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_mobilenetv2(
        data_dir=args.data_dir,
        manifest_path=args.manifest_path,
        output_dir=args.output_dir,
        logs_dir=args.logs_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        use_amp=not args.no_amp,
        pretrained=not args.no_pretrained,
        overwrite=args.overwrite,
    )
