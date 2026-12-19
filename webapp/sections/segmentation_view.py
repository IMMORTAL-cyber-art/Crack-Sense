"""Crack Segmentation section - U-Net inference controls and structured results display."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from src.config import load_settings
from src.segmentation.inference import get_unet_checkpoint_status, predict_crack_mask
from src.segmentation.measurements import quantify_crack_mask, render_segmentation_overlay
from webapp.sections.gradcam_results import render_gradcam_results
from webapp.sections.upload_inspection import render_thermal_validation_status


def render_crack_segmentation(palette: dict[str, str], on_navigate) -> None:
    """Render U-Net crack segmentation workspace."""
    # Page header
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Run geometry-preserving U-Net inference to obtain pixel-level crack masks and probability maps.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check for active image
    image: Image.Image | None = st.session_state.get("active_image")
    image_hash: str | None = st.session_state.get("active_image_hash")
    image_meta: dict | None = st.session_state.get("active_image_meta")

    if image is None or image_hash is None or image_meta is None:
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">🖼️</div>
                <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">No active inspection image</div>
                <div style="font-size: 0.875rem; color: {palette['text_secondary']}; margin-bottom: 1.5rem;">Load or upload an image in the Image Upload section first.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to Image Upload", type="primary"):
            on_navigate("Image Upload and Inspection")
        return

    # Display modality warnings
    for w in image_meta.get("warnings", []):
        st.warning(w)

    # Thermal gate: never run the RGB-trained U-Net on thermal images or present RGB output as thermal detection.
    is_thermal = image_meta.get("modality") == "Thermal Inspection"
    if is_thermal:
        st.warning(
            "Thermal Inspection image: RGB U-Net segmentation is disabled. The RGB-trained model is not "
            "validated for thermal crack detection; see Thermal Validation Status below."
        )
        render_thermal_validation_status(palette)

    # Model status and controls
    cfg = load_settings()
    unet_cfg = cfg["unet"]
    status = get_unet_checkpoint_status()

    # Status card
    if status["available"]:
        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-card-header">
                    <div>
                        <div class="cs-card-title">Model Ready</div>
                        <div class="cs-card-subtitle">{status['model_role']}: {status['model_version']} ({status['size_mb']} MB)</div>
                    </div>
                    <span class="cs-badge cs-badge-ok">READY</span>
                </div>
                <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-top: 0.5rem; font-size: 0.8rem;">
                    <div><span style="color: {palette['muted']};">Input:</span> <span style="font-weight: 500;">{status['input_size'][1]}×{status['input_size'][0]} px</span></div>
                    <div><span style="color: {palette['muted']};">Val Dice:</span> <span style="font-weight: 500;">{status['val_dice']}</span></div>
                    <div><span style="color: {palette['muted']};">Val IoU:</span> <span style="font-weight: 500;">{status['val_iou']}</span></div>
                    <div><span style="color: {palette['muted']};">Epoch:</span> <span style="font-weight: 500;">{status['epoch']}</span></div>
                </div>
                <div style="margin-top: 0.75rem; font-size: 0.75rem; color: {palette['text_secondary']};">
                    Validation-only macro metrics at original resolution (129 images). No independent test evaluation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="cs-card" style="border-color: {palette['warning_border']}; background: {palette['warning_bg']};">
                <div class="cs-card-header">
                    <div>
                        <div class="cs-card-title">Model Weights Missing</div>
                        <div class="cs-card-subtitle">Checkpoint not found at expected path</div>
                    </div>
                    <span class="cs-badge cs-badge-warn">PENDING</span>
                </div>
                <div style="margin-top: 0.5rem; font-size: 0.85rem; color: {palette['text_secondary']};">
                    Expected: <code style="background: {palette['code_bg']}; padding: 0.15rem 0.4rem; border-radius: 4px;">{status['checkpoint_path']}</code><br>
                    Train U-Net using <code style="background: {palette['code_bg']}; padding: 0.15rem 0.4rem; border-radius: 4px;">python -m src.segmentation.train</code> or restore the v2 checkpoint artifact.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Inference Controls
    st.markdown('<div class="cs-section-header">Inference Controls</div>', unsafe_allow_html=True)
    
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 2])
    
    with col_ctrl1:
        threshold = st.slider(
            "Mask Probability Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(unet_cfg.get("mask_threshold", 0.5)),
            step=0.05,
            key="seg_threshold_slider",
            help="Pixels with probability ≥ threshold are classified as crack",
        )

    with col_ctrl2:
        overlay_alpha = st.slider(
            "Overlay Opacity",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            key="seg_overlay_alpha",
            help="Opacity of crack overlay on original image",
        )

    with col_ctrl3:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)  # Align with sliders
        if status["available"] and not is_thermal:
            if st.button("Run U-Net Segmentation", type="primary", use_container_width=True):
                try:
                    with st.spinner("Running geometry-preserving U-Net inference..."):
                        res = predict_crack_mask(
                            image,
                            threshold=threshold,
                            overlay_alpha=overlay_alpha,
                        )
                    st.session_state["active_segmentation"] = res
                    st.session_state["active_segmentation_hash"] = image_hash
                    st.session_state["active_measurements"] = res["measurements"]
                    st.rerun()
                except Exception as exc:
                    st.session_state.pop("active_segmentation", None)
                    st.session_state.pop("active_measurements", None)
                    st.error(f"U-Net inference failed: {exc}")
        else:
            st.button("Run U-Net Segmentation", type="primary", use_container_width=True, disabled=True)

    # Import External Mask
    with st.expander("Import External Binary Mask (Optional)", expanded=not status["available"]):
        st.caption("Upload a binary mask image (white crack pixels on black background) for inspection or measurement.")
        mask_file = st.file_uploader(
            "Binary mask image",
            type=["png", "bmp", "tif", "tiff", "jpg", "jpeg"],
            key="manual_mask_uploader",
        )
        if mask_file is not None:
            raw_bytes = np.frombuffer(mask_file.getvalue(), dtype=np.uint8)
            decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
            if decoded is None:
                st.error("Could not decode uploaded mask image.")
            else:
                if decoded.shape[:2] != (image.height, image.width):
                    decoded = cv2.resize(decoded, (image.width, image.height), interpolation=cv2.INTER_NEAREST)
                bin_mask = (decoded > 127).astype(np.uint8)
                meas = quantify_crack_mask(bin_mask, min_component_pixels=int(unet_cfg.get("min_crack_pixels", 10)))
                overlay = render_segmentation_overlay(image, bin_mask, alpha=overlay_alpha)
                st.session_state["active_segmentation"] = {
                    "model_version": "Imported External Mask (Not U-Net Prediction)",
                    "crack_present": meas["crack_detected"],
                    "classification_from_mask": "Cracked" if meas["crack_detected"] else "Non-cracked",
                    "segmentation_confidence_percent": None,
                    "crack_pixel_confidence_percent": None,
                    "threshold": None,
                    "inference_ms": 0.0,
                    "binary_mask": bin_mask,
                    "mask_image": Image.fromarray((bin_mask * 255).astype(np.uint8), mode="L"),
                    "overlay_image": overlay,
                    "measurements": meas,
                }
                st.session_state["active_segmentation_hash"] = image_hash
                st.session_state["active_measurements"] = meas
                st.success("External mask imported successfully.")
                st.rerun()

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Grad-CAM classifier attribution (independent of U-Net segmentation results).
    # Always accessible when an inspection image is active; never derived from U-Net output.
    st.markdown('<div class="cs-section-header">Grad-CAM (Classifier Attribution)</div>', unsafe_allow_html=True)

    _cache = st.session_state.get("analysis_cache", {})
    _active_hash = st.session_state.get("active_image_hash")
    _active_model = st.session_state.get("active_model")
    _gradcam_payload = None
    if _active_hash and _active_model:
        for _key, _payload in _cache.items():
            if _key.startswith(_active_hash + "::") and _key.endswith("::" + _active_model):
                _gradcam_payload = _payload
                break

    if _gradcam_payload is not None:
        render_gradcam_results(
            _gradcam_payload,
            analysis_image=image,
            display_image=image,
            model_name=_active_model,
        )
    else:
        st.info(
            "No Grad-CAM attribution available for this image. "
            "Open the **Image Upload** section and run **Classifier + Grad-CAM** to generate one."
        )

    # Results Display
    seg = st.session_state.get("active_segmentation")
    if (
        is_thermal
        and seg is not None
        and st.session_state.get("active_segmentation_hash") == image_hash
        and not str(seg.get("model_version", "")).startswith("Imported External Mask")
    ):
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">🔍</div>
                <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">U-Net results unavailable for thermal images</div>
                <div style="font-size: 0.85rem; color: {palette['text_secondary']};">Existing RGB U-Net output is not shown for Thermal Inspection images because it is not validated thermal crack detection. A manually imported external mask, if any, is measured separately and labeled as such.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    if seg is None or st.session_state.get("active_segmentation_hash") != image_hash:
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">🔍</div>
                <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">No segmentation results</div>
                <div style="font-size: 0.875rem; color: {palette['text_secondary']}; margin-bottom: 1.5rem;">Run U-Net segmentation or import a binary mask above.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Result Summary Cards
    m1, m2, m3, m4 = st.columns(4)
    
    with m1:
        det_class = seg["classification_from_mask"]
        det_color = palette['danger'] if det_class == "Cracked" else palette['success']
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Detection</div>
                <div class="cs-metric-value" style="color: {det_color};">{det_class}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m2:
        conf = seg.get("segmentation_confidence_percent")
        conf_text = f"{conf:.1f}%" if conf is not None else "N/A"
        conf_source = "External mask" if conf is None else "Model output"
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Mean Probability</div>
                <div class="cs-metric-value">{conf_text}</div>
                <div class="cs-metric-delta neutral">{conf_source}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m3:
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Crack Pixels</div>
                <div class="cs-metric-value">{seg['measurements']['crack_pixel_area']:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m4:
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Inference Time</div>
                <div class="cs-metric-value">{seg['inference_ms']} ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Visual Results Grid
    st.markdown('<div class="cs-section-header">Segmentation Outputs</div>', unsafe_allow_html=True)
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Original**")
        st.image(image, width="stretch")
    with c2:
        st.markdown("**Binary Mask**")
        st.image(seg["mask_image"], width="stretch")
    with c3:
        st.markdown("**Overlay**")
        st.image(seg["overlay_image"], width="stretch")
    with c4:
        if seg.get("confidence_image") is not None:
            st.markdown("**Probability Map**")
            st.image(seg["confidence_image"], width="stretch")
        else:
            st.markdown("**Probability Map**")
            st.info("Unavailable for imported mask")

    if seg.get("confidence_visualization_label"):
        st.caption(seg["confidence_visualization_label"])
    elif conf is not None:
        st.caption("Probability scores are not calibrated uncertainty estimates.")

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Actions
    col_act1, col_act2 = st.columns(2)
    with col_act1:
        if st.button("View Detailed Measurements", type="primary", use_container_width=True):
            on_navigate("Crack Measurements")
    with col_act2:
        pass  # PDF generation below

    # PDF Generation
    st.markdown('<div class="cs-subsection-header">Generate Report</div>', unsafe_allow_html=True)
    
    col_pdf1, col_pdf2 = st.columns([1, 3])
    with col_pdf1:
        if st.button("Generate PDF", key="seg_generate_pdf", use_container_width=True):
            try:
                from src.inspection.visual_report import render_visual_inspection_pdf
                seg_data = st.session_state.get("active_segmentation") or {}
                meas = seg_data.get("measurements") or st.session_state.get("active_measurements") or {}
                record = {
                    "inspection_id": "SEG-" + str(int(__import__("time").time())),
                    "inspection_date": __import__("datetime").datetime.now().isoformat(),
                    "structure_id": "Active Inspection",
                    "inspection_location": "Not recorded",
                    "model_version": seg_data.get("model_version"),
                    "input_resolution": seg_data.get("output_size"),
                    "probability_threshold": seg_data.get("threshold"),
                    "inference_ms": seg_data.get("inference_ms"),
                    "calibrated": False,
                    "mm_per_pixel": None,
                    "crack_pixel_area": meas.get("crack_pixel_area"),
                    "crack_area_ratio_percent": meas.get("crack_area_ratio_percent"),
                    "crack_length_px": meas.get("crack_length_px"),
                    "avg_crack_width_px": meas.get("avg_crack_width_px"),
                    "max_crack_width_px": meas.get("max_crack_width_px"),
                    "crack_count": meas.get("crack_count"),
                }
                evidence = {
                    "original_image": image,
                    "overlay": seg_data.get("overlay_image"),
                    "binary_mask": seg_data.get("binary_mask"),
                    "binary_mask_image": seg_data.get("mask_image"),
                    "probability_visualization": seg_data.get("confidence_image"),
                    "skeleton_visualization": None,
                    "width_visualization": None,
                }
                pdf_bytes = render_visual_inspection_pdf(record, {"name": "Active Inspection"}, evidence)
                st.session_state["seg_pdf_bytes"] = pdf_bytes
                st.session_state["seg_pdf_name"] = "inspection_report.pdf"
                st.success("PDF generated in memory.")
            except Exception as exc:
                st.error(f"Could not generate PDF: {exc}")

    with col_pdf2:
        pdf_bytes = st.session_state.get("seg_pdf_bytes")
        if pdf_bytes:
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name=st.session_state.get("seg_pdf_name", "inspection_report.pdf"),
                mime="application/pdf",
                use_container_width=True,
            )