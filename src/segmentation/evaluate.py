"""Standalone U-Net segmentation evaluation script for pixel-annotated test datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import load_settings, resolve_project_path
from src.segmentation.inference import load_unet_model
from src.segmentation.train import (
    CrackSegmentationDataset,
    discover_segmentation_pairs,
    evaluate_unet_loader,
    split_segmentation_pairs,
)


def evaluate_unet_dataset(
    data_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    split: str = "test",
    batch_size: int = 8,
    seed: int = 42,
) -> dict:
    """Evaluate trained CrackUNet on the requested split of a pixel-annotated dataset."""
    model, meta = load_unet_model(str(checkpoint_path) if checkpoint_path else None)
    pairs = discover_segmentation_pairs(data_dir)
    splits = split_segmentation_pairs(pairs, seed=seed)
    target_pairs = splits.get(split) or pairs

    dataset = CrackSegmentationDataset(
        target_pairs,
        input_size=meta["input_size"],
        mean=meta["mean"],
        std=meta["std"],
        augment=False,
        preserve_aspect_ratio=meta["preserve_aspect_ratio"],
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    device = next(model.parameters()).device
    metrics = evaluate_unet_loader(model, loader, device, threshold=meta["default_threshold"])
    metrics["model_version"] = meta["model_version"]
    metrics["split"] = split
    metrics["sample_count"] = len(target_pairs)

    out_path = resolve_project_path(load_settings()["paths"]["outputs_dir"]) / "unet_eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CrackUNet on pixel-annotated crack masks.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test", "all"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    res = evaluate_unet_dataset(args.data_dir, args.checkpoint, args.split, args.batch_size)
    print(json.dumps(res, indent=2))
