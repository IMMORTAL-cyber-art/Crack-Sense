"""
Multi-format, geometry-preserving image ingestion and preprocessing for Crack Sense.

Supports JPG, JPEG, PNG, BMP, TIFF, TIF, and WEBP uploads/files:
- Validates extension, size, pixel bounds, and decodability.
- Applies EXIF orientation correction when available.
- Handles grayscale, palette, RGBA, and 16-bit images cleanly.
- Preserves the original image without stretching.
- Produces an aspect-ratio-preserving letterboxed, normalized tensor for inference.
- Tags image modality and lighting metadata, attaching clear validation warnings
  for unvalidated modalities (e.g., Satellite, Thermal, Drone/UAV).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from src.config import load_settings


SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

MODALITY_OPTIONS = [
    "Smartphone Photograph",
    "DSLR / Digital Camera",
    "Drone / UAV Inspection",
    "Satellite Imagery",
    "Thermal Inspection",
    "Other / Unspecified",
]

LIGHTING_CONDITIONS = [
    "Normal Daylight",
    "Low-Light / Heavy Shadow",
    "Overexposed / Harsh Glare",
    "Artificial / Flash Lighting",
    "Mixed / Unknown",
]


class ImageValidationError(ValueError):
    """Raised when an uploaded or local image file is unsupported, oversized, or corrupted."""


@dataclass
class LoadedInspectionImage:
    """Container holding preserved original image, metadata, and modality warnings."""

    filename: str
    image_format: str
    file_size_bytes: int
    sha256: str
    source_image: Image.Image
    original_image: Image.Image
    original_width: int
    original_height: int
    original_mode: str
    was_grayscale: bool
    exif_orientation_applied: bool
    downsampled_for_memory: bool
    modality: str
    lighting_condition: str
    modality_warnings: list[str]
    metadata: dict[str, Any]


def _normalize_array_to_uint8_rgb(arr: np.ndarray, pil_mode: str) -> tuple[np.ndarray, bool]:
    """Convert arbitrary decoded image arrays (grayscale, 16-bit, RGBA, RGB) into uint8 RGB."""
    was_grayscale = arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1) or pil_mode in {"L", "LA", "I", "I;16", "F", "1"}

    if arr.dtype == np.uint16:
        arr_min = float(arr.min())
        arr_max = float(arr.max())
        if arr_max > arr_min:
            arr = ((arr.astype(np.float32) - arr_min) / (arr_max - arr_min) * 255.0).astype(np.uint8)
        else:
            arr = np.zeros_like(arr, dtype=np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        arr_min = float(np.nanmin(arr))
        arr_max = float(np.nanmax(arr))
        if arr_max <= 1.0 and arr_min >= 0.0:
            arr = (np.nan_to_num(arr, nan=0.0) * 255.0).astype(np.uint8)
        elif arr_max > arr_min:
            arr = ((np.nan_to_num(arr, nan=arr_min) - arr_min) / (arr_max - arr_min) * 255.0).astype(np.uint8)
        else:
            arr = np.zeros_like(arr, dtype=np.uint8)
    elif arr.dtype == bool:
        arr = (arr.astype(np.uint8) * 255)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        rgb = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3]
    else:
        raise ImageValidationError(f"Unsupported image channel shape: {arr.shape}")

    return np.ascontiguousarray(rgb, dtype=np.uint8), was_grayscale


def _build_modality_warnings(
    modality: str,
    lighting_condition: str,
    was_grayscale: bool,
    settings: dict[str, Any],
) -> list[str]:
    warnings: list[str] = []
    modalities_cfg = settings.get("image_ingestion", {}).get("modalities", {})
    mod_info = modalities_cfg.get(modality)
    if mod_info and mod_info.get("warning"):
        warnings.append(str(mod_info["warning"]))
    elif modality not in modalities_cfg:
        warnings.append(
            f"Image modality '{modality}' is not registered as validated for RGB concrete surface models."
        )

    if lighting_condition in {"Low-Light / Heavy Shadow", "Overexposed / Harsh Glare"}:
        warnings.append(
            f"Challenging lighting condition recorded ({lighting_condition}); shadow edges or glare may cause false positives or missed hairline cracks."
        )
    if was_grayscale and modality not in {"Thermal Inspection"}:
        warnings.append(
            "Input image is grayscale/single-channel; converted to 3-channel RGB for inference without altering geometry."
        )
    return warnings


def load_and_validate_image(
    source: bytes | bytearray | str | Path | Image.Image,
    filename: str | None = None,
    modality: str = "Smartphone Photograph",
    lighting_condition: str = "Normal Daylight",
    settings: dict[str, Any] | None = None,
) -> LoadedInspectionImage:
    """
    Validate and decode an image from bytes, file path, or PIL Image.

    Preserves the original EXIF-corrected image (safely capped only above
    `max_working_side_px` if extremely large to protect RAM while recording original size)
    and attaches modality + lighting validation warnings.
    """
    cfg = settings or load_settings()
    ingest_cfg = cfg.get("image_ingestion", {})
    allowed_exts = tuple(e.lower() for e in ingest_cfg.get("supported_extensions", SUPPORTED_EXTENSIONS))
    max_file_bytes = int(ingest_cfg.get("max_file_size_mb", 50)) * 1024 * 1024
    max_pixels = int(ingest_cfg.get("max_image_pixels", 64_000_000))
    max_working_side = int(ingest_cfg.get("max_working_side_px", 2048))

    raw_bytes: bytes
    resolved_name = filename or "uploaded_image"

    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = filename or path.name
        if not path.is_file():
            raise ImageValidationError(f"Image file not found: {path}")
        if path.suffix.lower() not in allowed_exts:
            raise ImageValidationError(
                f"Unsupported file extension '{path.suffix}'. Supported formats: {', '.join(allowed_exts)}"
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        if filename:
            ext = Path(filename).suffix.lower()
            if ext and ext not in allowed_exts:
                raise ImageValidationError(
                    f"Unsupported file extension '{ext}'. Supported formats: {', '.join(allowed_exts)}"
                )
    elif isinstance(source, Image.Image):
        buf = BytesIO()
        source.save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        resolved_name = filename or "in_memory_image.png"
    else:
        raise ImageValidationError("Unsupported image input type.")

    if len(raw_bytes) == 0:
        raise ImageValidationError(f"File '{resolved_name}' is empty (0 bytes).")
    if len(raw_bytes) > max_file_bytes:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(
            f"File '{resolved_name}' is {size_mb:.1f} MB, exceeding the {max_file_bytes // (1024 * 1024)} MB safety limit."
        )

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(BytesIO(raw_bytes)) as opened:
            img_format = (opened.format or Path(resolved_name).suffix.lstrip(".") or "UNKNOWN").upper()
            opened.load()

            exif = opened.getexif()
            orientation_tag = exif.get(274, 1) if exif else 1
            exif_applied = orientation_tag != 1
            transposed = ImageOps.exif_transpose(opened)

            orig_w, orig_h = transposed.size
            orig_mode = transposed.mode
            if orig_w <= 0 or orig_h <= 0:
                raise ImageValidationError(f"Image '{resolved_name}' has invalid dimensions ({orig_w}x{orig_h}).")

            # Normalize pixel depth / channels safely before creating preserved working PIL copy
            if transposed.mode == "P":
                transposed = transposed.convert("RGB")
            arr = np.asarray(transposed)
            rgb_arr, was_grayscale = _normalize_array_to_uint8_rgb(arr, orig_mode)
            source_image = Image.fromarray(rgb_arr, mode="RGB")
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            f"Image '{resolved_name}' exceeds safe pixel limits ({max_pixels:,} pixels)."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        if isinstance(exc, ImageValidationError):
            raise
        raise ImageValidationError(
            f"Could not decode '{resolved_name}'. The file may be corrupted or not a valid image ({exc})."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    downsampled_for_memory = False
    working_image = source_image
    if max_working_side > 0 and max(source_image.size) > max_working_side:
        working_image = source_image.copy()
        working_image.thumbnail((max_working_side, max_working_side), Image.Resampling.LANCZOS)
        downsampled_for_memory = True

    warnings = _build_modality_warnings(modality, lighting_condition, was_grayscale, cfg)
    modalities_cfg = ingest_cfg.get("modalities", {})
    validated_for_rgb = bool(modalities_cfg.get(modality, {}).get("validated_for_rgb_model", False))

    metadata = {
        "filename": resolved_name,
        "format": img_format,
        "file_size_bytes": len(raw_bytes),
        "sha256": sha256,
        "original_width": orig_w,
        "original_height": orig_h,
        "working_width": working_image.width,
        "working_height": working_image.height,
        "original_mode": orig_mode,
        "was_grayscale": was_grayscale,
        "exif_orientation_applied": exif_applied,
        "downsampled_for_memory": downsampled_for_memory,
        "modality": modality,
        "lighting_condition": lighting_condition,
        "validated_for_rgb_model": validated_for_rgb,
        "warnings": warnings,
    }

    return LoadedInspectionImage(
        filename=resolved_name,
        image_format=img_format,
        file_size_bytes=len(raw_bytes),
        sha256=sha256,
        source_image=source_image,
        original_image=working_image,
        original_width=orig_w,
        original_height=orig_h,
        original_mode=orig_mode,
        was_grayscale=was_grayscale,
        exif_orientation_applied=exif_applied,
        downsampled_for_memory=downsampled_for_memory,
        modality=modality,
        lighting_condition=lighting_condition,
        modality_warnings=warnings,
        metadata=metadata,
    )


def letterbox_resize(
    image_rgb: np.ndarray,
    target_size: tuple[int, int],
    pad_value: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Resize an RGB image while preserving its exact aspect ratio, padding to `target_size` (H, W).
    Prevents stretching that would distort crack width/length ratios.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image array with shape (H, W, 3).")

    src_h, src_w = image_rgb.shape[:2]
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Target size must be positive, got {target_size}")

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    transform_info = {
        "src_height": src_h,
        "src_width": src_w,
        "target_height": target_h,
        "target_width": target_w,
        "new_height": new_h,
        "new_width": new_w,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "scale": scale,
        "preserve_aspect_ratio": True,
    }
    return padded, transform_info


def prepare_inference_tensor(
    image: Image.Image | np.ndarray,
    target_size: tuple[int, int] = (256, 256),
    mean: list[float] | tuple[float, ...] = (0.485, 0.456, 0.406),
    std: list[float] | tuple[float, ...] = (0.229, 0.224, 0.225),
    preserve_aspect_ratio: bool = True,
    pad_value: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, np.ndarray, dict[str, Any]]:
    """
    Create a normalized PyTorch NCHW tensor from a preserved image without mutating it.
    Returns `(tensor_1chw, preprocessed_rgb_uint8, transform_info)`.
    """
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        rgb, _ = _normalize_array_to_uint8_rgb(image, "ndarray")
    else:
        raise TypeError("Input must be a PIL Image or NumPy array.")

    target_h, target_w = int(target_size[0]), int(target_size[1])
    if preserve_aspect_ratio:
        pre_rgb, transform_info = letterbox_resize(rgb, (target_h, target_w), pad_value=pad_value)
    else:
        src_h, src_w = rgb.shape[:2]
        pre_rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        transform_info = {
            "src_height": src_h,
            "src_width": src_w,
            "target_height": target_h,
            "target_width": target_w,
            "new_height": target_h,
            "new_width": target_w,
            "pad_top": 0,
            "pad_bottom": 0,
            "pad_left": 0,
            "pad_right": 0,
            "scale": min(target_w / src_w, target_h / src_h),
            "preserve_aspect_ratio": False,
        }

    norm = pre_rgb.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    norm = (norm - mean_arr) / std_arr

    chw = np.transpose(norm, (2, 0, 1)).copy()
    tensor = torch.from_numpy(chw).unsqueeze(0).to(device)
    return tensor, pre_rgb, transform_info


def unpad_and_resize_mask(
    mask_or_prob: np.ndarray,
    transform_info: dict[str, Any],
    is_probability: bool = False,
) -> np.ndarray:
    """
    Remove letterbox padding and resize a predicted mask/probability map back to
    the exact original image resolution (`src_height`, `src_width`).
    """
    top = int(transform_info["pad_top"])
    left = int(transform_info["pad_left"])
    new_h = int(transform_info["new_height"])
    new_w = int(transform_info["new_width"])
    src_h = int(transform_info["src_height"])
    src_w = int(transform_info["src_width"])

    cropped = mask_or_prob[top : top + new_h, left : left + new_w]
    interp = cv2.INTER_LINEAR if is_probability else cv2.INTER_NEAREST
    restored = cv2.resize(cropped, (src_w, src_h), interpolation=interp)
    if not is_probability:
        restored = (restored > 0).astype(np.uint8)
    return restored
