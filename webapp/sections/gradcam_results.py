"""Streamlit panel for actual classifier Grad-CAM results.

The panel is intentionally strict: a heatmap is displayed only when the
classification model produced finite, non-constant feature gradients and the
resulting heatmap/overlay match the input image geometry.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from webapp.utils import blend_gradcam_overlay

GRADCAM_HEADING = "Explainable AI – Grad-CAM Visualization"

_HEATMAP_MIN_STD = 0.002


def _to_rgb(image: Any) -> Image.Image | None:
    if not isinstance(image, Image.Image):
        return None
    return image.convert("RGB")


def _heatmap_is_meaningful(heatmap: Image.Image) -> bool:
    """Reject blank/constant heatmaps that would be misleading."""
    grayscale = np.asarray(heatmap.convert("L"), dtype=np.float32) / 255.0
    return bool(float(grayscale.std()) >= _HEATMAP_MIN_STD)


def _resize_to(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    if image.size == size:
        return image
    return image.resize(size, Image.Resampling.BILINEAR)


def prepare_gradcam_views(
    heatmap: Image.Image,
    overlay: Image.Image,
    analysis_image: Image.Image,
    display_image: Image.Image,
    opacity_pct: int,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, bool]:
    """Validate and align Grad-CAM images to the full-resolution display canvas.

    Returns:
        (heatmap, live_overlay, analysis_rgb, display_rgb, heatmap_was_upscaled)

    Raises:
        ValueError: if the heatmap is constant/blank or cannot be aligned to the
            input dimensions.
    """
    display_rgb = _to_rgb(display_image)
    analysis_rgb = _to_rgb(analysis_image)

    if display_rgb is None or analysis_rgb is None:
        raise ValueError("Input image must be a PIL image.")

    if not _heatmap_is_meaningful(heatmap):
        raise ValueError("Grad-CAM produced a constant/blank heatmap.")

    heatmap_was_upscaled = heatmap.size != display_rgb.size
    if heatmap_was_upscaled or overlay.size != display_rgb.size:
        # The model overlay is validated/aligned for shape consistency; the
        # displayed overlay is recomputed from the aligned heatmap so it always
        # matches the selected opacity.
        heatmap = _resize_to(heatmap, display_rgb.size)
        overlay = _resize_to(overlay, display_rgb.size)

    live_overlay = blend_gradcam_overlay(display_rgb, heatmap, opacity_pct)

    if live_overlay.size != display_rgb.size or heatmap.size != display_rgb.size:
        raise ValueError("Grad-CAM output could not be aligned to the input image.")

    return heatmap, live_overlay, analysis_rgb, display_rgb, heatmap_was_upscaled


def render_gradcam_results(
    payload: dict[str, Any],
    analysis_image: Image.Image,
    display_image: Image.Image,
    model_name: str,
) -> bool:
    """Render the three-view Grad-CAM panel.

    Args:
        payload: Output of :func:`webapp.utils.run_classification_and_gradcam`.
        analysis_image: Image the model actually classified (possibly a
            bounded working copy).
        display_image: Full-resolution image shown to the user.
        model_name: Classifier architecture name.

    Returns:
        True when a Grad-CAM heatmap and overlay were displayed, False when
        the panel showed a classification-only or error state.
    """
    prediction = payload.get("prediction_result") or {}
    gradcam = payload.get("gradcam_result")
    gradcam_error = payload.get("gradcam_error")

    st.markdown(f"### {GRADCAM_HEADING}")
    st.caption(
        "The heatmap highlights image regions that most influenced the CNN's "
        "classification prediction. It is generated from the trained model's "
        "final convolutional feature maps and class-specific gradients."
    )

    if not prediction:
        st.error("Classification result is unavailable; no Grad-CAM visualization is displayed.")
        return False

    try:
        confidence = float(prediction.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    st.write(
        f"**Predicted class:** {prediction.get('predicted_class', '—')} "
        f"(`{prediction.get('prediction', '—')}`) · "
        f"**Confidence:** {confidence:.2f}% · "
        f"**Model:** {prediction.get('model_name', model_name)}"
    )

    if gradcam is None:
        st.error(
            f"Grad-CAM could not be generated for {model_name}: "
            f"{gradcam_error or 'unknown error'}. "
            "The classification prediction is shown above, but no heatmap is displayed "
            "to avoid presenting a misleading or fabricated visualization."
        )
        return False

    heatmap = gradcam.get("heatmap_image")
    overlay = gradcam.get("overlay_image")

    if not isinstance(heatmap, Image.Image) or not isinstance(overlay, Image.Image):
        st.error("Grad-CAM output is incomplete; no heatmap is displayed.")
        return False

    opacity_pct = st.slider(
        "Grad-CAM Overlay Opacity (%)",
        min_value=0,
        max_value=100,
        value=45,
        step=1,
        key="gradcam_opacity_slider",
    )

    try:
        heatmap, live_overlay, _, display_rgb, heatmap_was_upscaled = prepare_gradcam_views(
            heatmap,
            overlay,
            analysis_image,
            display_image,
            opacity_pct,
        )
    except ValueError as exc:
        st.error(f"Grad-CAM could not be displayed: {exc} No heatmap is shown.")
        return False

    col_original, col_heatmap, col_overlay = st.columns(3)
    with col_original:
        st.image(
            display_rgb,
            caption=f"Original Image ({display_rgb.width}×{display_rgb.height} px)",
            width="stretch",
        )
    with col_heatmap:
        st.image(
            heatmap,
            caption=f"{model_name} — Grad-CAM Heatmap",
            width="stretch",
        )
    with col_overlay:
        st.image(
            live_overlay,
            caption=f"{model_name} — Grad-CAM Overlay ({opacity_pct}% opacity)",
            width="stretch",
        )

    if heatmap_was_upscaled:
        st.caption(
            "The heatmap was computed on a bounded working copy and upscaled to the "
            "original resolution; geometry and aspect ratio are preserved."
        )

    st.caption(
        f"Target layer: `{gradcam.get('target_layer', 'final convolutional layer')}` · "
        f"Generated at {payload.get('computed_at', 'unknown time')} "
        f"({payload.get('gradcam_ms', '—')} ms). "
        "Warm colours indicate higher attribution; cool colours indicate lower attribution. "
        "Grad-CAM is classification explainability and is **not** a pixel-level crack "
        "segmentation mask or a substitute for U-Net segmentation output."
    )
    return True
