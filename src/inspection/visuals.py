"""Lossless derived visual evidence for saved crack inspection masks."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.segmentation.measurements import _skeletonize_binary_mask, _distance_transform_safe


def build_mask_visual_evidence(binary_mask: np.ndarray) -> dict[str, Image.Image]:
    """Build skeleton and local-width views from an already saved binary mask.

    This function never runs model inference. Width colors encode twice the
    distance-transform radius at skeleton pixels and are a visualization of
    the existing pixel-space width estimate.
    """
    mask = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError("Inspection mask must be a 2D binary array.")

    skeleton = _skeletonize_binary_mask(mask)
    skeleton_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    skeleton_rgb[mask > 0] = (65, 65, 65)
    skeleton_rgb[skeleton > 0] = (255, 196, 0)

    distance = _distance_transform_safe(mask)
    widths = distance * 2.0
    positive = widths[skeleton > 0]
    width_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    if positive.size:
        maximum = float(np.max(positive))
        scaled = np.zeros(mask.shape, dtype=np.uint8)
        if maximum > 0:
            scaled[skeleton > 0] = np.clip(widths[skeleton > 0] / maximum * 255.0, 0, 255).astype(np.uint8)
        width_rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        width_rgb[skeleton == 0] = (245, 247, 250)
    else:
        width_rgb[:] = (245, 247, 250)
    return {
        "skeleton": Image.fromarray(skeleton_rgb, mode="RGB"),
        "width_visualization": Image.fromarray(width_rgb, mode="RGB"),
    }
