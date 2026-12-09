"""
Crack mask geometric measurement, calibration, and overlay rendering.

Strictly separates pixel-space measurements from calibrated physical measurements
(mm, cm, m^2). Physical units are ONLY computed when a valid scale calibration
(`mm_per_pixel > 0`) is supplied. Crack depth is never inferred from surface photos.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize
except ImportError:
    _skimage_skeletonize = None


def calibrate_scale_from_reference(
    reference_length_mm: float | None = None,
    reference_pixels: float | None = None,
    mm_per_pixel: float | None = None,
) -> dict[str, Any]:
    """
    Compute and validate scale calibration (`mm_per_pixel`).
    Accepts either direct `mm_per_pixel` or a known reference dimension (`reference_length_mm / reference_pixels`).
    """
    if mm_per_pixel is not None:
        if not math.isfinite(float(mm_per_pixel)) or mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be greater than zero.")
        return {
            "calibrated": True,
            "method": "direct_scale",
            "mm_per_pixel": float(mm_per_pixel),
            "px_per_mm": round(1.0 / float(mm_per_pixel), 6),
        }

    if reference_length_mm is not None or reference_pixels is not None:
        if reference_length_mm is None or reference_pixels is None:
            raise ValueError("Both reference_length_mm and reference_pixels are required for reference calibration.")
        if (
            not math.isfinite(float(reference_length_mm))
            or not math.isfinite(float(reference_pixels))
            or reference_length_mm <= 0
            or reference_pixels <= 0
        ):
            raise ValueError("Reference length and reference pixel span must both be positive.")
        scale = float(reference_length_mm) / float(reference_pixels)
        return {
            "calibrated": True,
            "method": "reference_dimension",
            "reference_length_mm": float(reference_length_mm),
            "reference_pixels": float(reference_pixels),
            "mm_per_pixel": scale,
            "px_per_mm": round(1.0 / scale, 6),
        }

    return {
        "calibrated": False,
        "method": "uncalibrated_pixel_only",
        "mm_per_pixel": None,
        "px_per_mm": None,
    }


def _skeletonize_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Compute 1-pixel-wide topological skeleton using scikit-image or morphological fallback."""
    binary = (mask > 0).astype(np.uint8)
    if int(binary.sum()) == 0:
        return binary

    if _skimage_skeletonize is not None:
        return _skimage_skeletonize(binary > 0).astype(np.uint8)

    skel = np.zeros_like(binary)
    temp = binary.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(temp, kernel)
        opened = cv2.dilate(eroded, kernel)
        diff = cv2.subtract(temp, opened)
        skel = cv2.bitwise_or(skel, diff)
        temp = eroded
        if cv2.countNonZero(temp) == 0:
            break
    return (skel > 0).astype(np.uint8)


def _estimate_skeleton_length_px(skel: np.ndarray) -> float:
    """
    Estimate arc length along an 8-connected skeleton in pixels.
    Counts each orthogonal 4-neighbor edge as 1.0 and each diagonal 8-neighbor
    edge as sqrt(2), so a branch/junction pixel contributes one edge per incident
    arm (no double counting). Falls back to pixel count for isolated single-pixel
    components.
    """
    pts = (skel > 0).astype(np.uint8)
    n_pixels = int(pts.sum())
    if n_pixels == 0:
        return 0.0
    if n_pixels == 1:
        return 1.0

    # Horizontal & vertical edges
    horiz = int(np.sum(pts[:, :-1] & pts[:, 1:]))
    vert = int(np.sum(pts[:-1, :] & pts[1:, :]))
    # Diagonal edges
    diag1 = int(np.sum(pts[:-1, :-1] & pts[1:, 1:]))
    diag2 = int(np.sum(pts[:-1, 1:] & pts[1:, :-1]))

    length = float(horiz + vert) + float(diag1 + diag2) * float(np.sqrt(2.0))
    return max(length, float(n_pixels)) if length == 0.0 else length


def _distance_transform_safe(binary_mask: np.ndarray) -> np.ndarray:
    """Compute finite L2 distance transform even if mask touches borders or fills the frame."""
    padded = cv2.copyMakeBorder(binary_mask, 1, 1, 1, 1, borderType=cv2.BORDER_CONSTANT, value=0)
    dist_padded = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    return dist_padded[1:-1, 1:-1].astype(np.float64)


def extract_crack_components(
    binary_mask: np.ndarray,
    min_component_pixels: int = 10,
) -> list[dict[str, Any]]:
    """
    Separate individual crack regions using 8-connected component analysis.
    Filters tiny isolated specks smaller than `min_component_pixels`.

    Counting is component-based (not skeleton-endpoint based): a single branching
    (Y-junction) crack remains one 8-connected component and is therefore counted
    once, so junctions never inflate the crack count. Two physically separate
    cracks are counted as two components.
    """
    mask = (binary_mask > 0).astype(np.uint8)
    if int(mask.sum()) == 0:
        return []

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components: list[dict[str, Any]] = []
    comp_idx = 0
    for lbl in range(1, num_labels):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < min_component_pixels:
            continue
        comp_idx += 1
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        comp_mask = (labels == lbl).astype(np.uint8)
        dist = _distance_transform_safe(comp_mask)
        skel = _skeletonize_binary_mask(comp_mask)
        length_px = _estimate_skeleton_length_px(skel)
        widths = dist[skel > 0] * 2.0
        avg_w_px = float(area_px / length_px) if length_px > 0 else 0.0
        max_w_px = float(np.max(widths)) if widths.size > 0 else avg_w_px

        components.append({
            "crack_id": f"C-{comp_idx:02d}",
            "area_px": area_px,
            "length_px": round(length_px, 2),
            "avg_width_px": round(avg_w_px, 2),
            "max_width_px": round(max_w_px, 2),
            "bbox": [x, y, w, h],
            "centroid_px": [round(cx, 2), round(cy, 2)],
        })

    components.sort(key=lambda c: c["area_px"], reverse=True)
    for idx, comp in enumerate(components, start=1):
        comp["crack_id"] = f"C-{idx:02d}"
    return components


def quantify_crack_mask(
    binary_mask: np.ndarray,
    mm_per_pixel: float | None = None,
    min_component_pixels: int = 10,
    calibration_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute pixel-level crack measurements from a binary segmentation mask (0/1 or 0/255).

    Formulas:
    - Crack area (calibrated): A = crack_pixels * (mm_per_pixel ** 2)
    - Crack length: skeletonized crack mask arc length
    - Average crack width: Average width = Crack area / Crack skeleton length
    - Max crack width: 2 * max(distance transform along skeleton)
    - Crack density: Total crack length / Inspected surface area

    Physical mm / cm / m^2 values are ONLY computed when `mm_per_pixel > 0`.
    Crack depth is always marked unavailable from surface imagery.
    """
    mask = (binary_mask > 0).astype(np.uint8)
    height, width = mask.shape[:2]
    total_pixels = int(mask.size)
    crack_pixels = int(mask.sum())
    non_crack_pixels = total_pixels - crack_pixels
    area_ratio_percent = float(crack_pixels / total_pixels * 100.0) if total_pixels > 0 else 0.0

    components = extract_crack_components(mask, min_component_pixels=min_component_pixels)
    crack_count = len(components)

    if crack_pixels > 0:
        dist = _distance_transform_safe(mask)
        skel = _skeletonize_binary_mask(mask)
        length_px = _estimate_skeleton_length_px(skel)
        avg_width_px = float(crack_pixels / length_px) if length_px > 0 else 0.0
        skel_widths = dist[skel > 0] * 2.0
        max_width_px = float(np.max(skel_widths)) if skel_widths.size > 0 else avg_width_px
        crack_density_px = float(length_px / total_pixels) if total_pixels > 0 else 0.0
    else:
        length_px = 0.0
        avg_width_px = 0.0
        max_width_px = 0.0
        crack_density_px = 0.0

    cal_valid = bool(
        mm_per_pixel is not None
        and isinstance(mm_per_pixel, (int, float))
        and math.isfinite(float(mm_per_pixel))
        and float(mm_per_pixel) > 0
    )
    cal_meta = calibration_info or calibrate_scale_from_reference(mm_per_pixel=mm_per_pixel if cal_valid else None)

    metrics: dict[str, Any] = {
        # A crack is "detected" only when at least one connected component meets
        # the minimum size. Sub-threshold specks that merely sum past the pixel
        # threshold must NOT be reported as a detected crack.
        "crack_detected": crack_count > 0,
        "calibrated": cal_valid,
        "unit_mode": "Calibrated Physical + Pixel" if cal_valid else "Pixel Only (Uncalibrated)",
        "calibration": cal_meta,
        "image_width_px": int(width),
        "image_height_px": int(height),
        "total_pixels": total_pixels,
        "crack_pixel_area": crack_pixels,
        "non_crack_pixel_area": non_crack_pixels,
        "crack_area_ratio_percent": round(area_ratio_percent, 4),
        "crack_length_px": round(length_px, 2),
        "avg_crack_width_px": round(avg_width_px, 2),
        "max_crack_width_px": round(max_width_px, 2),
        "crack_count": crack_count,
        "crack_density_px_per_px2": round(crack_density_px, 6),
        "components": components,
        # Surface RGB images cannot measure crack depth
        "crack_depth_available": False,
        "crack_depth_mm": None,
        "crack_depth_note": "Unavailable from ordinary surface photographs; requires calibrated NDT (e.g., UPV or GPR).",
    }

    if cal_valid:
        scale = float(mm_per_pixel)
        area_per_pixel_mm2 = scale * scale
        inspected_area_mm2 = float(total_pixels) * area_per_pixel_mm2
        inspected_area_m2 = inspected_area_mm2 / 1_000_000.0
        crack_area_mm2 = float(crack_pixels) * area_per_pixel_mm2
        crack_length_mm = length_px * scale
        avg_width_mm = avg_width_px * scale
        max_width_mm = max_width_px * scale
        # Crack density = Total crack length / Inspected surface area
        crack_density_mm_per_mm2 = (crack_length_mm / inspected_area_mm2) if inspected_area_mm2 > 0 else 0.0
        crack_density_m_per_m2 = ((crack_length_mm / 1000.0) / inspected_area_m2) if inspected_area_m2 > 0 else 0.0

        metrics.update({
            "mm_per_pixel": round(scale, 6),
            "area_per_pixel_mm2": round(area_per_pixel_mm2, 6),
            "inspected_surface_area_mm2": round(inspected_area_mm2, 2),
            "inspected_surface_area_m2": round(inspected_area_m2, 6),
            "crack_area_mm2": round(crack_area_mm2, 2),
            "crack_area_cm2": round(crack_area_mm2 / 100.0, 4),
            "crack_length_mm": round(crack_length_mm, 2),
            "crack_length_cm": round(crack_length_mm / 10.0, 3),
            "avg_crack_width_mm": round(avg_width_mm, 3),
            "max_crack_width_mm": round(max_width_mm, 3),
            "crack_density_mm_per_mm2": round(crack_density_mm_per_mm2, 6),
            "crack_density_m_per_m2": round(crack_density_m_per_m2, 4),
        })

    # Explicitly distinguish measured, estimated/derived, and unavailable values
    # so downstream consumers never present an estimate as a calibrated measurement.
    metrics["value_provenance"] = {
        "crack_pixel_area": "measured (count of positive mask pixels)",
        "crack_area_ratio_percent": "derived (crack pixels / total image pixels)",
        "crack_count": "measured (8-connected components >= min size; junction-robust)",
        "crack_length_px": "estimated (skeleton arc length)",
        "avg_crack_width_px": "estimated (crack area / skeleton length)",
        "max_crack_width_px": "estimated (2 x max distance transform along skeleton)",
        "crack_density_px_per_px2": "derived (skeleton length / total image pixels)",
        "physical_measurements": "calibrated" if cal_valid else "unavailable (no valid scale calibration)",
        "crack_depth_mm": "unavailable (requires calibrated NDT, not surface photos)",
    }

    return metrics


def render_segmentation_overlay(
    original_image: Image.Image | np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.45,
    crack_color_rgb: tuple[int, int, int] = (239, 68, 68),
    draw_contours: bool = True,
) -> Image.Image:
    """Create a clean visual overlay highlighting segmented crack pixels on the original image."""
    if isinstance(original_image, Image.Image):
        base = np.asarray(original_image.convert("RGB"), dtype=np.uint8).copy()
    else:
        base = np.asarray(original_image, dtype=np.uint8).copy()

    mask = (binary_mask > 0).astype(np.uint8)
    if mask.shape[:2] != base.shape[:2]:
        mask = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)

    overlay = base.copy()
    color_layer = np.zeros_like(base)
    color_layer[:, :] = crack_color_rgb
    blend_alpha = max(0.0, min(1.0, float(alpha)))

    crack_bool = mask > 0
    if np.any(crack_bool):
        overlay[crack_bool] = (
            (1.0 - blend_alpha) * base[crack_bool].astype(np.float32)
            + blend_alpha * color_layer[crack_bool].astype(np.float32)
        ).astype(np.uint8)
        if draw_contours:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (250, 204, 21), 1)

    return Image.fromarray(overlay, mode="RGB")
