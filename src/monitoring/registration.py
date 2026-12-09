"""
Image alignment, crack component matching, and progression comparison for Crack Monitoring.

Prevents false comparisons between unrelated photographs: if feature matching or
post-alignment visual correlation fails configured quality thresholds, alignment is
marked unreliable and manual confirmation is required before reporting progression.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.config import load_settings
from src.segmentation.measurements import extract_crack_components, quantify_crack_mask


def _to_gray_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def _normalized_correlation(a: np.ndarray, b: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    """Compute Pearson correlation in [-1, 1] between two grayscale images over valid pixels."""
    if valid_mask is not None:
        pts_a = a[valid_mask > 0].astype(np.float32)
        pts_b = b[valid_mask > 0].astype(np.float32)
    else:
        pts_a = a.ravel().astype(np.float32)
        pts_b = b.ravel().astype(np.float32)

    if pts_a.size < 100:
        return 0.0
    std_a = float(np.std(pts_a))
    std_b = float(np.std(pts_b))
    if std_a < 1e-6 or std_b < 1e-6:
        return 0.0
    corr = float(np.mean((pts_a - np.mean(pts_a)) * (pts_b - np.mean(pts_b))) / (std_a * std_b))
    return corr


def align_inspection_images(
    previous_image: Image.Image | np.ndarray,
    current_image: Image.Image | np.ndarray,
    previous_mask: np.ndarray | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Align `previous_image` (and optional `previous_mask`) into `current_image` coordinates
    using ORB keypoints + RANSAC partial-affine transform, with correlation verification.
    """
    cfg = (settings or load_settings()).get("monitoring", {})
    min_good = int(cfg.get("min_orb_good_matches", 12))
    min_inlier_ratio = float(cfg.get("min_inlier_ratio", 0.25))
    min_corr = float(cfg.get("min_ecc_correlation", 0.45))

    prev_gray = _to_gray_uint8(previous_image)
    curr_gray = _to_gray_uint8(current_image)
    curr_h, curr_w = curr_gray.shape[:2]

    prev_rgb = np.asarray(previous_image.convert("RGB"), dtype=np.uint8) if isinstance(previous_image, Image.Image) else np.asarray(previous_image, dtype=np.uint8)

    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(curr_gray, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return {
            "alignment_reliable": False,
            "requires_manual_confirmation": True,
            "method": "orb_affine",
            "reason": "Insufficient visual features detected to verify that both photos show the same concrete surface.",
            "good_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "correlation": round(_normalized_correlation(
                cv2.resize(prev_gray, (curr_w, curr_h)), curr_gray
            ), 4),
            "transform_matrix": None,
            "aligned_previous_image": None,
            "aligned_previous_mask": None,
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < min_good:
        return {
            "alignment_reliable": False,
            "requires_manual_confirmation": True,
            "method": "orb_affine",
            "reason": (
                f"Only {len(good)} feature matches found (minimum {min_good} required). "
                "The photos may be from different angles, lighting, or unrelated locations."
            ),
            "good_matches": len(good),
            "inliers": 0,
            "inlier_ratio": 0.0,
            "correlation": 0.0,
            "transform_matrix": None,
            "aligned_previous_image": None,
            "aligned_previous_mask": None,
        }

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0
    )
    if matrix is None or inlier_mask is None:
        return {
            "alignment_reliable": False,
            "requires_manual_confirmation": True,
            "method": "orb_affine",
            "reason": "Geometric registration failed to find a consistent spatial transform.",
            "good_matches": len(good),
            "inliers": 0,
            "inlier_ratio": 0.0,
            "correlation": 0.0,
            "transform_matrix": None,
            "aligned_previous_image": None,
            "aligned_previous_mask": None,
        }

    inliers = int(inlier_mask.sum())
    inlier_ratio = float(inliers / max(len(good), 1))

    warped_gray = cv2.warpAffine(prev_gray, matrix, (curr_w, curr_h), flags=cv2.INTER_LINEAR)
    ones_mask = np.ones_like(prev_gray, dtype=np.uint8) * 255
    valid_warp = cv2.warpAffine(ones_mask, matrix, (curr_w, curr_h), flags=cv2.INTER_NEAREST)
    corr = _normalized_correlation(warped_gray, curr_gray, valid_mask=valid_warp)

    reliable = bool(inliers >= min_good and inlier_ratio >= min_inlier_ratio and corr >= min_corr)
    warped_rgb = cv2.warpAffine(prev_rgb, matrix, (curr_w, curr_h), flags=cv2.INTER_LINEAR)
    warped_mask = None
    if previous_mask is not None:
        pm = (previous_mask > 0).astype(np.uint8)
        warped_mask = (cv2.warpAffine(pm, matrix, (curr_w, curr_h), flags=cv2.INTER_NEAREST) > 0).astype(np.uint8)

    reason = (
        "Images aligned and verified reliably."
        if reliable
        else (
            f"Low registration confidence (inliers={inliers}, ratio={inlier_ratio:.2f}, correlation={corr:.2f}). "
            "Manual confirmation is required to verify these photographs show the same concrete region."
        )
    )

    return {
        "alignment_reliable": reliable,
        "requires_manual_confirmation": not reliable,
        "method": "orb_affine",
        "reason": reason,
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio": round(inlier_ratio, 4),
        "correlation": round(corr, 4),
        "transform_matrix": matrix.tolist(),
        "aligned_previous_image": Image.fromarray(warped_rgb, mode="RGB"),
        "aligned_previous_mask": warped_mask,
    }


def match_crack_components(
    previous_mask: np.ndarray,
    current_mask: np.ndarray,
    max_distance_px: float | None = None,
    min_component_pixels: int = 10,
) -> dict[str, Any]:
    """
    Match individual crack components between an aligned previous mask and current mask.
    """
    if max_distance_px is None:
        max_distance_px = float(load_settings().get("monitoring", {}).get("max_centroid_match_distance_px", 60.0))

    prev_comps = extract_crack_components(previous_mask, min_component_pixels=min_component_pixels)
    curr_comps = extract_crack_components(current_mask, min_component_pixels=min_component_pixels)

    used_curr: set[int] = set()
    matched: list[dict[str, Any]] = []
    unmatched_prev: list[dict[str, Any]] = []

    for p in prev_comps:
        px, py = p["centroid_px"]
        best_idx = None
        best_dist = float("inf")
        for idx, c in enumerate(curr_comps):
            if idx in used_curr:
                continue
            cx, cy = c["centroid_px"]
            dist = float(np.hypot(cx - px, cy - py))
            if dist <= max_distance_px and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is not None:
            used_curr.add(best_idx)
            c = curr_comps[best_idx]
            matched.append({
                "previous_crack_id": p["crack_id"],
                "current_crack_id": c["crack_id"],
                "centroid_distance_px": round(best_dist, 2),
                "previous_area_px": p["area_px"],
                "current_area_px": c["area_px"],
                "delta_area_px": c["area_px"] - p["area_px"],
                "previous_length_px": p["length_px"],
                "current_length_px": c["length_px"],
                "delta_length_px": round(c["length_px"] - p["length_px"], 2),
                "previous_avg_width_px": p["avg_width_px"],
                "current_avg_width_px": c["avg_width_px"],
                "delta_avg_width_px": round(c["avg_width_px"] - p["avg_width_px"], 2),
            })
        else:
            unmatched_prev.append(p)

    new_cracks = [c for idx, c in enumerate(curr_comps) if idx not in used_curr]
    return {
        "matched_cracks": matched,
        "new_cracks": new_cracks,
        "unmatched_previous_cracks": unmatched_prev,
    }


def _pct_delta(prev_val: float, curr_val: float) -> float | None:
    if prev_val <= 0:
        return None if curr_val <= 0 else 100.0
    return round(((curr_val - prev_val) / prev_val) * 100.0, 2)


def compare_inspections(
    previous_record: dict[str, Any],
    current_record: dict[str, Any],
    previous_image: Image.Image | np.ndarray | None = None,
    current_image: Image.Image | np.ndarray | None = None,
    previous_mask: np.ndarray | None = None,
    current_mask: np.ndarray | None = None,
    manual_confirmed: bool = False,
) -> dict[str, Any]:
    """
    Compare a previous inspection record with a current inspection record.
    Performs spatial alignment first when images are provided; refuses automatic
    matching if alignment is unreliable and `manual_confirmed` is False.
    """
    alignment_info: dict[str, Any] = {
        "alignment_reliable": True,
        "requires_manual_confirmation": False,
        "method": "record_only",
        "reason": "No image pair supplied; comparing stored inspection metrics only.",
    }
    matched_info: dict[str, Any] = {"matched_cracks": [], "new_cracks": [], "unmatched_previous_cracks": []}

    if previous_image is not None and current_image is not None:
        alignment_info = align_inspection_images(
            previous_image=previous_image,
            current_image=current_image,
            previous_mask=previous_mask,
        )
    elif previous_mask is not None and current_mask is not None:
        # No image pair supplied to register the masks: if their pixel dimensions
        # differ they live in different coordinate frames and must not be compared
        # directly without manual confirmation.
        prev_shape = np.asarray(previous_mask).shape[:2]
        curr_shape = np.asarray(current_mask).shape[:2]
        if prev_shape != curr_shape:
            alignment_info = {
                "alignment_reliable": False,
                "requires_manual_confirmation": True,
                "method": "mask_only",
                "reason": (
                    f"Previous mask {prev_shape} and current mask {curr_shape} have different dimensions "
                    "and no image pair was supplied to register them. Manual confirmation is required."
                ),
                "good_matches": 0,
                "inliers": 0,
                "inlier_ratio": 0.0,
                "correlation": 0.0,
                "transform_matrix": None,
                "aligned_previous_image": None,
                "aligned_previous_mask": None,
            }

    blocked_unconfirmed = bool(alignment_info.get("requires_manual_confirmation") and not manual_confirmed)

    if not blocked_unconfirmed and previous_mask is not None and current_mask is not None:
        aligned_prev_mask = alignment_info.get("aligned_previous_mask")
        mask_to_compare = aligned_prev_mask if aligned_prev_mask is not None else previous_mask
        matched_info = match_crack_components(mask_to_compare, current_mask)

        # If alignment was performed, re-quantify the aligned previous mask in the
        # CURRENT image frame. Both masks are then in current-image pixel coordinates,
        # so both are converted to millimetres with the current image scale for a
        # physically consistent comparison (never the stale previous-frame record).
        if aligned_prev_mask is not None:
            prev_m = quantify_crack_mask(
                aligned_prev_mask,
                mm_per_pixel=current_record.get("mm_per_pixel"),
            )
            prev_m["value_source"] = "aligned_previous_mask_in_current_frame"
        else:
            prev_m = previous_record
            prev_m["value_source"] = "stored_previous_record"
    else:
        prev_m = previous_record
        prev_m["value_source"] = "stored_previous_record"

    prev_area_px = float(prev_m.get("crack_pixel_area", 0.0))
    curr_area_px = float(current_record.get("crack_pixel_area", 0.0))
    prev_len_px = float(prev_m.get("crack_length_px", 0.0))
    curr_len_px = float(current_record.get("crack_length_px", 0.0))
    prev_avg_w_px = float(prev_m.get("avg_crack_width_px", 0.0))
    curr_avg_w_px = float(current_record.get("avg_crack_width_px", 0.0))
    prev_max_w_px = float(prev_m.get("max_crack_width_px", 0.0))
    curr_max_w_px = float(current_record.get("max_crack_width_px", 0.0))

    comparison: dict[str, Any] = {
        "previous_inspection_id": previous_record.get("inspection_id"),
        "current_inspection_id": current_record.get("inspection_id"),
        "previous_date": previous_record.get("inspection_date"),
        "current_date": current_record.get("inspection_date"),
        "alignment": {k: v for k, v in alignment_info.items() if k not in {"aligned_previous_image", "aligned_previous_mask"}},
        "aligned_previous_image": alignment_info.get("aligned_previous_image"),
        "aligned_previous_mask": alignment_info.get("aligned_previous_mask"),
        "manual_confirmed": manual_confirmed,
        "comparison_blocked_pending_confirmation": blocked_unconfirmed,
        "deltas_px": None if blocked_unconfirmed else {
            "area_change_px": round(curr_area_px - prev_area_px, 2),
            "area_change_percent": _pct_delta(prev_area_px, curr_area_px),
            "length_change_px": round(curr_len_px - prev_len_px, 2),
            "length_change_percent": _pct_delta(prev_len_px, curr_len_px),
            "avg_width_change_px": round(curr_avg_w_px - prev_avg_w_px, 2),
            "avg_width_change_percent": _pct_delta(prev_avg_w_px, curr_avg_w_px),
            "max_width_change_px": round(curr_max_w_px - prev_max_w_px, 2),
        },
        "deltas_mm": None,
        "previous_value_source": prev_m.get("value_source"),
        "component_matching": matched_info,
    }

    prev_mm_fields = ("crack_area_mm2", "crack_length_mm", "avg_crack_width_mm", "max_crack_width_mm")
    curr_mm_fields = ("crack_area_mm2", "crack_length_mm", "avg_crack_width_mm", "max_crack_width_mm")
    if (
        not blocked_unconfirmed
        and prev_m.get("calibrated")
        and current_record.get("calibrated")
        and all(prev_m.get(f) is not None for f in prev_mm_fields)
        and all(current_record.get(f) is not None for f in curr_mm_fields)
    ):
        # Previous values come from the aligned previous mask (current frame); current
        # values from the current record. Both use the current image's mm_per_pixel.
        comparison["deltas_mm"] = {
            "area_change_mm2": round(float(current_record["crack_area_mm2"]) - float(prev_m["crack_area_mm2"]), 3),
            "length_change_mm": round(float(current_record["crack_length_mm"]) - float(prev_m["crack_length_mm"]), 3),
            "avg_width_change_mm": round(float(current_record["avg_crack_width_mm"]) - float(prev_m["avg_crack_width_mm"]), 3),
            "max_width_change_mm": round(float(current_record["max_crack_width_mm"]) - float(prev_m["max_crack_width_mm"]), 3),
        }
        comparison["deltas_mm_basis"] = (
            "Previous crack re-quantified from the aligned previous mask in the current image frame; "
            "both masks converted with the current image scale "
            f"(mm_per_pixel={current_record.get('mm_per_pixel')})."
        )

    return comparison
