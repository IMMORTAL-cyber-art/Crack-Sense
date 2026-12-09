"""Crack Sense U-Net segmentation, metrics, calibration, and measurement package."""

from src.segmentation.inference import (
    clear_unet_cache,
    get_unet_checkpoint_status,
    load_unet_model,
    predict_crack_mask,
)
from src.segmentation.measurements import (
    calibrate_scale_from_reference,
    extract_crack_components,
    quantify_crack_mask,
    render_segmentation_overlay,
)
from src.segmentation.metrics import compute_segmentation_metrics
from src.segmentation.unet import CrackUNet, DEFAULT_UNET_CHECKPOINT, is_segmentation_available

__all__ = [
    "CrackUNet",
    "DEFAULT_UNET_CHECKPOINT",
    "calibrate_scale_from_reference",
    "clear_unet_cache",
    "compute_segmentation_metrics",
    "extract_crack_components",
    "get_unet_checkpoint_status",
    "is_segmentation_available",
    "load_unet_model",
    "predict_crack_mask",
    "quantify_crack_mask",
    "render_segmentation_overlay",
]
