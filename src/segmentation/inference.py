"""
U-Net segmentation inference pipeline for Crack Sense.

Uses the single CrackUNet architecture from src/segmentation/unet.py and the
aspect-ratio-preserving preprocessing from src/imaging/loader.py so inference
always matches training configuration without distorting crack geometry.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
import math
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from src.config import load_settings, resolve_project_path
from src.imaging.loader import _normalize_array_to_uint8_rgb, prepare_inference_tensor, unpad_and_resize_mask
from src.segmentation.measurements import quantify_crack_mask, render_segmentation_overlay
from src.segmentation.unet import CrackUNet, DEFAULT_UNET_CHECKPOINT, is_segmentation_available

# Configurable GitHub Release base URL for missing U-Net checkpoints (env or Streamlit secrets).
DEFAULT_RELEASE_BASE_URL = os.environ.get("CRACKSENSE_RELEASE_BASE_URL", "").strip().rstrip("/")

# Registry of the three U-Net checkpoints that may be hosted via GitHub Releases.
UNET_CHECKPOINT_REGISTRY: dict[str, dict[str, Any]] = {
    "unet_fresh_concrete_v1_best.pth": {
        "role": "baseline",
        "release_asset": "unet_fresh_concrete_v1_best.pth",
        "url_env": "CRACKSENSE_UNET_URL_V1",
    },
    "unet_fresh_concrete_v2_384_best.pth": {
        "role": "candidate",
        "release_asset": "unet_fresh_concrete_v2_384_best.pth",
        "url_env": "CRACKSENSE_UNET_URL_V2",
    },
    "unet_v2_dataset1695_384_best.pth": {
        "role": "dataset_1695",
        "release_asset": "unet_v2_dataset1695_384_best.pth",
        "url_env": "CRACKSENSE_UNET_URL_DATASET1695",
    },
}


def _resolve_unet_release_url(checkpoint_path: Path) -> str:
    """Resolve optional remote URL for a U-Net checkpoint from env/Streamlit secrets."""
    name = checkpoint_path.name
    cfg = UNET_CHECKPOINT_REGISTRY.get(name, {})
    url_env = cfg.get("url_env", "")
    if url_env and os.environ.get(url_env):
        return os.environ[url_env].strip()
    base_url = DEFAULT_RELEASE_BASE_URL
    if not base_url:
        try:
            import streamlit as st

            if "CRACKSENSE_RELEASE_BASE_URL" in st.secrets:
                base_url = str(st.secrets["CRACKSENSE_RELEASE_BASE_URL"]).strip().rstrip("/")
            elif url_env and url_env in st.secrets:
                return str(st.secrets[url_env]).strip()
        except Exception:
            pass
    asset = cfg.get("release_asset", name)
    if base_url and asset:
        return f"{base_url}/{asset}"
    return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_unet_checkpoint(checkpoint_path: str | Path | None = None) -> Path:
    """Ensure the U-Net checkpoint exists locally; download + SHA256-verify if missing."""
    settings = load_settings()
    ckpt = Path(checkpoint_path) if checkpoint_path else resolve_project_path(settings["paths"]["unet_checkpoint"])
    if ckpt.is_file() and ckpt.stat().st_size > 0:
        return ckpt

    download_url = _resolve_unet_release_url(ckpt)
    if not download_url:
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {ckpt}\n"
            "Place the trained .pth file under outputs/checkpoints/ or configure "
            "CRACKSENSE_RELEASE_BASE_URL in Streamlit Cloud Secrets."
        )

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt.with_suffix(".pth.tmp")
    try:
        import requests

        with requests.get(download_url, stream=True, timeout=600, allow_redirects=True) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded U-Net checkpoint is empty: {ckpt}")
        # Optional SHA256 verification (env: CRACKSENSE_UNET_SHA256_<STEM_UPPER>)
        expected = os.environ.get(f"CRACKSENSE_UNET_SHA256_{ckpt.stem.upper().replace('-', '_')}", "").strip().lower()
        if expected:
            actual = _sha256_file(tmp_path)
            if actual != expected:
                raise RuntimeError(
                    f"SHA256 mismatch for {ckpt.name}: expected {expected}, got {actual}"
                )
        os.replace(tmp_path, ckpt)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return ckpt


def get_unet_checkpoint_source_status(checkpoint_path: str | Path | None = None) -> dict[str, Any]:
    """Non-mutating status of local file vs configured GitHub Release URL."""
    settings = load_settings()
    ckpt = Path(checkpoint_path) if checkpoint_path else resolve_project_path(settings["paths"]["unet_checkpoint"])
    if ckpt.is_file() and ckpt.stat().st_size > 0:
        return {
            "status": "local",
            "available_locally": True,
            "release_configured": bool(_resolve_unet_release_url(ckpt)),
            "size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2),
            "sha256": _sha256_file(ckpt),
        }
    has_url = bool(_resolve_unet_release_url(ckpt))
    return {
        "status": "release" if has_url else "missing",
        "available_locally": False,
        "release_configured": has_url,
        "size_mb": 0.0,
        "sha256": None,
    }


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_unet_checkpoint_status(checkpoint_path: str | Path | None = None) -> dict[str, Any]:
    """Inspect U-Net checkpoint availability and safe metadata without loading weights into GPU."""
    settings = load_settings()
    ckpt = Path(checkpoint_path) if checkpoint_path else resolve_project_path(settings["paths"]["unet_checkpoint"])
    registered = None
    for role in ("candidate", "baseline"):
        model_info = settings.get("segmentation_models", {}).get(role, {})
        registered_path = resolve_project_path(model_info["checkpoint"]) if model_info.get("checkpoint") else None
        if registered_path is not None and registered_path.resolve() == ckpt.resolve():
            registered = {**model_info, "registry_role": role}
            break
    available = is_segmentation_available(ckpt)
    info: dict[str, Any] = {
        "available": available,
        "checkpoint_path": str(ckpt),
        "size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2) if available else 0.0,
        "model_version": "untrained",
        "epoch": "N/A",
        "val_iou": "N/A",
        "val_dice": "N/A",
    }
    info.update({
        "val_precision": "N/A",
        "val_recall": "N/A",
        "model_role": registered.get("role", "Unregistered") if registered else "Unregistered",
        "input_size": list(registered.get("input_size", settings["unet"]["input_size"])) if registered else list(settings["unet"]["input_size"]),
        "validation_metric_scope": registered.get("validation_metrics", {}).get("scope") if registered else None,
        "test_metrics": None,
    })
    if registered:
        info["model_version"] = str(registered.get("model_version", "registered_unet"))
        info["epoch"] = registered.get("best_epoch", "N/A")
        info["checkpoint_input_size"] = registered.get("input_size", info["input_size"])
        metrics = registered.get("validation_metrics", {})
        for field in ("dice", "iou", "precision", "recall"):
            if isinstance(metrics.get(field), (int, float)):
                info[f"val_{field}"] = f"{metrics[field]:.6f}"
    if available and not registered:
        try:
            data = torch.load(ckpt, map_location="cpu", weights_only=True)
            info["model_version"] = str(data.get("model_version", data.get("architecture", "unet_v1")))
            info["epoch"] = data.get("epoch", "N/A")
            info["checkpoint_input_size"] = data.get("input_size", info["input_size"])
            if not registered and isinstance(data.get("val_iou"), (int, float)):
                info["val_iou"] = f"{data['val_iou']:.4f}"
            if not registered and isinstance(data.get("val_dice"), (int, float)):
                info["val_dice"] = f"{data['val_dice']:.4f}"
        except Exception:
            info["metadata_error"] = "Checkpoint exists but its metadata could not be read."
    return info


@lru_cache(maxsize=2)
def load_unet_model(checkpoint_path: str | Path | None = None) -> tuple[CrackUNet, dict[str, Any]]:
    """Load trained CrackUNet checkpoint once and cache in memory."""
    settings = load_settings()
    unet_cfg = settings["unet"]
    ckpt_path = ensure_unet_checkpoint(checkpoint_path)

    if not is_segmentation_available(ckpt_path):
        raise FileNotFoundError(
            f"Trained U-Net checkpoint not found at {ckpt_path}. "
            "Train U-Net on a pixel-annotated crack mask dataset using `python -m src.segmentation.train`."
        )

    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Could not read U-Net checkpoint '{ckpt_path}': {exc}") from exc
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

    in_channels = int(checkpoint.get("in_channels", unet_cfg["in_channels"])) if isinstance(checkpoint, dict) else int(unet_cfg["in_channels"])
    out_channels = int(checkpoint.get("out_channels", unet_cfg["out_channels"])) if isinstance(checkpoint, dict) else int(unet_cfg["out_channels"])
    features = tuple(checkpoint.get("features", unet_cfg["features"])) if isinstance(checkpoint, dict) else tuple(unet_cfg["features"])

    model = CrackUNet(in_channels=in_channels, out_channels=out_channels, features=features)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint weights do not match the CrackUNet architecture: {ckpt_path}") from exc
    model.to(DEVICE)
    model.eval()

    model_role = "Unregistered"
    for role in ("candidate", "baseline"):
        model_info = settings.get("segmentation_models", {}).get(role, {})
        registered_path = resolve_project_path(model_info["checkpoint"]) if model_info.get("checkpoint") else None
        if registered_path is not None and registered_path.resolve() == ckpt_path.resolve():
            model_role = str(model_info.get("role", role))
            break
    meta = {
        "checkpoint_path": str(ckpt_path),
        "model_role": model_role,
        "model_version": str(checkpoint.get("model_version", "CrackUNet-v1")) if isinstance(checkpoint, dict) else "CrackUNet-v1",
        "input_size": tuple(checkpoint.get("input_size", unet_cfg["input_size"])) if isinstance(checkpoint, dict) else tuple(unet_cfg["input_size"]),
        "mean": list(checkpoint.get("normalization", {}).get("mean", unet_cfg["mean"])) if isinstance(checkpoint, dict) else list(unet_cfg["mean"]),
        "std": list(checkpoint.get("normalization", {}).get("std", unet_cfg["std"])) if isinstance(checkpoint, dict) else list(unet_cfg["std"]),
        "preserve_aspect_ratio": bool(checkpoint.get("preserve_aspect_ratio", unet_cfg.get("preserve_aspect_ratio", True))) if isinstance(checkpoint, dict) else bool(unet_cfg.get("preserve_aspect_ratio", True)),
        "pad_value": int(checkpoint.get("pad_value", unet_cfg.get("pad_value", 0))) if isinstance(checkpoint, dict) else int(unet_cfg.get("pad_value", 0)),
        "default_threshold": float(checkpoint.get("mask_threshold", unet_cfg.get("mask_threshold", 0.5))) if isinstance(checkpoint, dict) else float(unet_cfg.get("mask_threshold", 0.5)),
    }
    return model, meta


def clear_unet_cache() -> None:
    """Clear cached U-Net model (useful after training or in tests)."""
    load_unet_model.cache_clear()


def predict_crack_mask(
    image: Image.Image | np.ndarray,
    checkpoint_path: str | Path | None = None,
    threshold: float | None = None,
    mm_per_pixel: float | None = None,
    overlay_alpha: float = 0.45,
    calibration_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run U-Net segmentation on an image, restore mask to original dimensions without
    geometric distortion, derive crack presence & confidence, and compute measurements.
    """
    if isinstance(image, Image.Image):
        if image.width <= 0 or image.height <= 0:
            raise ValueError("Image dimensions must be positive.")
        orig_pil = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.ndim not in (2, 3) or array.shape[0] <= 0 or array.shape[1] <= 0:
            raise ValueError(f"Expected a non-empty grayscale or color image array, got shape {array.shape}.")
        if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
            raise ValueError(f"Expected 1, 3, or 4 image channels, got shape {array.shape}.")
        if not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_:
            raise ValueError(f"Unsupported image pixel dtype: {array.dtype}.")
        if not np.isfinite(array).all():
            raise ValueError("Image pixels must contain only finite values.")
        rgb_array, _ = _normalize_array_to_uint8_rgb(array, "ndarray")
        orig_pil = Image.fromarray(rgb_array, mode="RGB")
    else:
        raise TypeError("Image input must be a decoded PIL Image or NumPy array. Validate uploaded files with load_and_validate_image first.")

    settings = load_settings()
    unet_cfg = settings["unet"]
    model, meta = load_unet_model(str(checkpoint_path) if checkpoint_path else None)

    eff_threshold = float(threshold if threshold is not None else meta["default_threshold"])
    if not math.isfinite(eff_threshold) or not 0.0 <= eff_threshold <= 1.0:
        raise ValueError(f"Mask threshold must be between 0 and 1, got {eff_threshold}.")
    min_crack_pixels = int(unet_cfg.get("min_crack_pixels", 10))

    tensor, _, transform_info = prepare_inference_tensor(
        image=orig_pil,
        target_size=meta["input_size"],
        mean=meta["mean"],
        std=meta["std"],
        preserve_aspect_ratio=meta["preserve_aspect_ratio"],
        pad_value=meta["pad_value"],
        device=DEVICE,
    )

    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        probs_padded = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    prob_map = unpad_and_resize_mask(probs_padded, transform_info, is_probability=True)
    prob_map = np.clip(prob_map, 0.0, 1.0).astype(np.float32)
    binary_mask = (prob_map >= eff_threshold).astype(np.uint8)

    crack_pixels = int(binary_mask.sum())

    measurements = quantify_crack_mask(
        binary_mask,
        mm_per_pixel=mm_per_pixel,
        min_component_pixels=min_crack_pixels,
        calibration_info=calibration_info,
    )
    # Crack presence uses the same component-based rule as quantify_crack_mask so
    # crack_detected, crack_count, and the Cracked/Non-cracked label stay consistent
    # (sub-threshold specks that only sum past the pixel count are not a crack).
    crack_present = bool(measurements["crack_count"] > 0)
    measurements["crack_detected"] = crack_present

    if crack_pixels > 0:
        crack_region_confidence = float(np.mean(prob_map[binary_mask > 0])) * 100.0
    else:
        crack_region_confidence = 0.0
    non_crack_confidence = float(np.mean(1.0 - prob_map[binary_mask == 0])) * 100.0 if np.any(binary_mask == 0) else 0.0
    overall_confidence = crack_region_confidence if crack_present else non_crack_confidence

    mask_image = Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L")
    overlay_image = render_segmentation_overlay(orig_pil, binary_mask, alpha=overlay_alpha)
    probability_u8 = np.round(prob_map * 255.0).astype(np.uint8)
    confidence_rgb = cv2.cvtColor(cv2.applyColorMap(probability_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    confidence_image = Image.fromarray(confidence_rgb, mode="RGB")

    return {
        "model_version": meta["model_version"],
        "model_role": meta["model_role"],
        "checkpoint_path": meta["checkpoint_path"],
        "device": str(DEVICE),
        "threshold": eff_threshold,
        "inference_ms": inference_ms,
        "crack_present": crack_present,
        "classification_from_mask": "Cracked" if crack_present else "Non-cracked",
        "segmentation_confidence_percent": round(overall_confidence, 2),
        "crack_pixel_confidence_percent": round(crack_region_confidence, 2),
        "max_crack_probability_percent": round(float(np.max(prob_map)) * 100.0, 2),
        "binary_mask": binary_mask,
        "probability_map": prob_map,
        "confidence_image": confidence_image,
        "confidence_visualization_label": "Predicted crack probability; not calibrated uncertainty",
        "output_size": [int(binary_mask.shape[1]), int(binary_mask.shape[0])],
        "mask_image": mask_image,
        "overlay_image": overlay_image,
        "measurements": measurements,
        "transform_info": transform_info,
    }
