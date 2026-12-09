# =============================================================================
# src/classification/train.py
#
# Purpose:
#   Modular training loop for ResNet-50, MobileNetV2 and EfficientNet-B0.
#   Features:
#     - Independent training per architecture
#     - Validation loss tracking with early stopping (patience)
#     - CrossEntropyLoss with AdamW optimizer and CosineAnnealingLR
#     - Comprehensive checkpoint saving with full model metadata
#     - Cross-platform device mapping (CPU / CUDA)
# =============================================================================

import os
from pathlib import Path
import time
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.classification.model import get_model
from src.classification.dataset import (
    create_dataloaders,
    CLASS_TO_LABEL,
    IMAGE_SIZE,
    MEAN,
    STD,
    DEFAULT_DATA_DIR,
)


def train_epoch(model, loader, criterion, optimizer, device):
    """Execute one training epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels).item()
        total += labels.size(0)

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def validate_epoch(model, loader, criterion, device):
    """Evaluate model on the validation split."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels).item()
            total += labels.size(0)

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def train_model(
    model_name: str,
    data_dir: str = DEFAULT_DATA_DIR,
    output_dir: str = "models",
    logs_dir: str = "outputs",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-4,
    patience: int = 5,
    seed: int = 42,
    pretrained: bool = True
):
    """
    Train a classification model and save best checkpoint based on validation loss.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[CrackSense] Initializing Training: {model_name.upper()} on device: {device}")

    # Step 1: Create DataLoaders
    loaders, summary, _, dup_report = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        seed=seed
    )
    print(f"[CrackSense] Splits Loaded: Train={summary['train']}, Val={summary['validation']}, Test={summary['test']}")

    # Step 2: Instantiate Model
    model = get_model(model_name, pretrained=pretrained, num_classes=2)
    model = model.to(device)

    # Step 3: Optimizer, Loss, Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # Directories
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(logs_dir).mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = Path(output_dir) / f"{model_name}_best.pth"
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_loss = float("inf")
    patience_counter = 0

    # Step 4: Training Loop
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        t_loss, t_acc = train_epoch(model, loaders["train"], criterion, optimizer, device)
        v_loss, v_acc = validate_epoch(model, loaders["validation"], criterion, device)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {t_loss:.4f} - Acc: {t_acc*100:.2f}% | "
            f"Val Loss: {v_loss:.4f} - Acc: {v_acc*100:.2f}%"
        )

        # Early Stopping & Checkpoint Saving
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            patience_counter = 0

            checkpoint = {
                "architecture": model_name,
                "model_state_dict": model.state_dict(),
                "class_to_label": CLASS_TO_LABEL,
                "image_size": IMAGE_SIZE,
                "normalization": {"mean": MEAN.tolist(), "std": STD.tolist()},
                "epoch": epoch,
                "val_loss": v_loss,
                "val_acc": v_acc,
            }
            torch.save(checkpoint, best_checkpoint_path)
            print(f"  --> Saved new best checkpoint to {best_checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[CrackSense] Early stopping triggered after {epoch} epochs.")
                break

    elapsed = time.time() - start_time
    print(f"[CrackSense] Training complete in {elapsed/60:.2f} minutes.")

    # Save training history log
    log_path = Path(logs_dir) / f"{model_name}_history.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history
