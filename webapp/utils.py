"""
Shared utilities for CrackSense Streamlit UI:
- Sample image manifest loading
- Checkpoint status & metadata inspection
- Fast in-memory Grad-CAM opacity blending without rerunning model inference
"""

from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from src.classification.gradcam import generate_gradcam
from src.classification.inference import MODEL_REGISTRY, get_checkpoint_source_status, predict_image
from src.classification.model import models as _torchvision_models
from src.monitoring import MonitoringStore
from src.segmentation.inference import get_unet_checkpoint_status


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
SAMPLES_MANIFEST_PATH = SAMPLES_DIR / "samples_manifest.json"


def load_sample_catalog() -> list[dict[str, Any]]:
    """
    Load built-in sample images from assets/samples/samples_manifest.json,
    plus any optional user-added dam images under assets/samples/dam/.
    """
    items: list[dict[str, Any]] = []
    if SAMPLES_MANIFEST_PATH.is_file():
        with open(SAMPLES_MANIFEST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data.get("samples", []):
            img_path = SAMPLES_DIR / entry["filename"]
            if img_path.is_file():
                items.append({**entry, "path": img_path})

    dam_dir = SAMPLES_DIR / "dam"
    if dam_dir.is_dir():
        for p in sorted(dam_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                items.append({
                    "id": f"dam_{p.stem}",
                    "filename": p.name,
                    "display_name": f"Dam Sample — {p.name}",
                    "source_dataset": "Dam Sample Library",
                    "source_member": str(p.relative_to(PROJECT_ROOT)),
                    "structure_note": "Dam surface inspection sample",
                    "is_dam_image": True,
                    "verified_label": None,
                    "verified_class": "Unlabeled / User Provided",
                    "path": p,
                })
    return items


def blend_gradcam_overlay(
    original_image: Image.Image,
    heatmap_image: Image.Image,
    opacity_percent: int,
) -> Image.Image:
    """
    Blend original RGB image and precomputed Grad-CAM heatmap in memory.
    - 0%   -> original image only
    - 50%  -> equal 50/50 blend
    - 100% -> full Grad-CAM heatmap
    Does NOT trigger PyTorch model inference or gradient backpropagation.
    """
    alpha = max(0.0, min(1.0, float(opacity_percent) / 100.0))
    orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
    heat_rgb = np.asarray(heatmap_image.convert("RGB"), dtype=np.uint8)

    if heat_rgb.shape[:2] != orig_rgb.shape[:2]:
        heat_rgb = cv2.resize(
            heat_rgb,
            (orig_rgb.shape[1], orig_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    if alpha == 0.0:
        return Image.fromarray(orig_rgb)
    if alpha == 1.0:
        return Image.fromarray(heat_rgb)

    blended = cv2.addWeighted(orig_rgb, 1.0 - alpha, heat_rgb, alpha, 0)
    return Image.fromarray(blended)


@lru_cache(maxsize=1)
def _read_checkpoint_metadata_cached() -> dict[str, dict[str, Any]]:
    """Read checkpoint metadata once per process so UI reruns never reload 270 MB files."""
    meta_map: dict[str, dict[str, Any]] = {}
    for name, cfg in MODEL_REGISTRY.items():
        ckpt_path = cfg["checkpoint"]
        meta: dict[str, Any] = {"epoch": "—", "val_accuracy": "—", "val_loss": "—"}
        if ckpt_path.is_file() and ckpt_path.stat().st_size > 0:
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                val_metrics = ckpt.get("validation_metrics", {}) or {}
                meta["epoch"] = ckpt.get("saved_epoch", ckpt.get("epoch", "—"))
                val_acc = ckpt.get(
                    "saved_val_accuracy",
                    ckpt.get(
                        "val_accuracy",
                        ckpt.get("val_acc", ckpt.get("best_val_accuracy", val_metrics.get("accuracy"))),
                    ),
                )
                val_loss = ckpt.get(
                    "saved_val_loss",
                    ckpt.get("val_loss", ckpt.get("validation_loss")),
                )
                if isinstance(val_acc, (int, float)):
                    meta["val_accuracy"] = f"{val_acc * 100:.2f}%"
                if isinstance(val_loss, (int, float)):
                    meta["val_loss"] = f"{val_loss:.5f}"
            except Exception:
                pass
        meta_map[name] = meta
    return meta_map


def get_checkpoint_inventory(include_metadata: bool = True) -> list[dict[str, Any]]:
    """Inspect model checkpoint availability (local vs GitHub Release) and cached safe metadata."""
    cached_meta = _read_checkpoint_metadata_cached() if include_metadata else {}
    inventory = []
    for name, cfg in MODEL_REGISTRY.items():
        status_info = get_checkpoint_source_status(name)
        meta = cached_meta.get(name, {"epoch": "—", "val_accuracy": "—", "val_loss": "—"})
        inventory.append({
            "model_name": name,
            "architecture": cfg["architecture"],
            "available_locally": status_info["available_locally"],
            "release_configured": status_info["release_configured"],
            "source_status": status_info["status"],
            "size_mb": status_info["size_mb"],
            "epoch": meta["epoch"],
            "val_accuracy": meta["val_accuracy"],
            "val_loss": meta["val_loss"],
        })
    return inventory


def compute_image_sha256(image_bytes: bytes) -> str:
    """Compute SHA-256 hash of raw image bytes for cache/session state matching."""
    return hashlib.sha256(image_bytes).hexdigest()


def is_torchvision_available() -> bool:
    """Return True if torchvision is installed in the current environment."""
    return _torchvision_models is not None


def get_monitoring_store() -> MonitoringStore:
    """Return a session-scoped MonitoringStore so visitors cannot share records."""
    try:
        import streamlit as st
        if "monitoring_store" not in st.session_state:
            import tempfile
            session_dir = Path(tempfile.mkdtemp(prefix="cracksense_session_"))
            st.session_state["monitoring_store"] = MonitoringStore(session_dir)
            st.session_state["monitoring_store_dir"] = session_dir
        return st.session_state["monitoring_store"]
    except Exception:
        return MonitoringStore()


def run_classification_and_gradcam(
    image: Image.Image,
    model_name: str,
    require_gradcam: bool = True,
) -> dict[str, Any]:
    """Execute actual model classification and Grad-CAM generation with timing.

    When ``require_gradcam`` is False, classification still runs if Grad-CAM
    fails; the returned payload then contains ``gradcam_result=None`` and a
    ``gradcam_error`` string so the UI can decline to show a heatmap.
    """
    import time

    t0 = time.perf_counter()
    prediction_result = predict_image(image, model_name=model_name)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    gradcam_error = None
    try:
        gradcam_result = generate_gradcam(image, model_name=model_name)
    except Exception as exc:
        gradcam_result = None
        gradcam_error = f"{type(exc).__name__}: {exc}"
        if require_gradcam:
            raise RuntimeError(f"Grad-CAM generation failed: {gradcam_error}") from exc
    gradcam_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "prediction_result": prediction_result,
        "gradcam_result": gradcam_result,
        "gradcam_error": gradcam_error,
        "inference_ms": round(infer_ms, 1),
        "gradcam_ms": round(gradcam_ms, 1),
        "computed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
