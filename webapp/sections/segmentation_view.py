"""Crack Segmentation section: primary U-Net pixel-level segmentation workflow."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from src.config import load_settings
from src.segmentation.inference import get_unet_checkpoint_status, predict_crack_mask
from src.segmentation.measurements import quantify_crack_mask, render_segmentation_overlay


def render_crack_segmentation(palette: dict[str, str], on_navigate) -> None:
    """Render U-Net crack segmentation workspace."""
    st.markdown('<div class="cs-section-header">Crack Segmentation (U-Net)</div>', unsafe_allow_html=True)
    st.caption(
        "CrackUNet-v2-384 is the selected candidate; v1 is retained as the baseline. "
        "Candidate scores shown here are validation-only, not independent test results."
    )

    image: Image.Image | None = st.session_state.get("active_image")
    image_hash: str | None = st.session_state.get("active_image_hash")
    image_meta: dict | None = st.session_state.get("active_image_meta")

    if image is None or image_hash is None or image_meta is None:
        st.info("No active inspection image selected. Load or upload an image first.")
        if st.button("Go to Image Upload and Inspection", type="primary"):
            on_navigate("Image Upload and Inspection")
        return

    for w in image_meta.get("warnings", []):
        st.warning(w)

    cfg = load_settings()
    unet_cfg = cfg["unet"]
    status = get_unet_checkpoint_status()

    c_ctrl, c_stat = st.columns([1.2, 1.0])
    with c_stat:
        if status["available"]:
            st.success(f"{status['model_role']}: `{status['model_version']}` ({status['size_mb']} MB)")
            st.caption(f"Input: {status['input_size'][1]} × {status['input_size'][0]} px. Validation-only macro scores at original image resolution (129 images): Dice {status['val_dice']}, IoU {status['val_iou']}, precision {status['val_precision']}, recall {status['val_recall']}. No independent test metrics are available.")
        else:
            st.warning(
                f"Selected candidate checkpoint was not found: `{status['checkpoint_path']}`. "
                "Restore the v2 checkpoint artifact to enable automatic segmentation."
            )

    with c_ctrl:
        threshold = st.slider(
            "Mask Probability Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(unet_cfg.get("mask_threshold", 0.5)),
            step=0.05,
            key="seg_threshold_slider",
        )
        overlay_alpha = st.slider(
            "Overlay Opacity",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            key="seg_overlay_alpha",
        )

    if status["available"]:
        if st.button("Run U-Net Segmentation", type="primary"):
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
            except Exception as exc:
                st.session_state.pop("active_segmentation", None)
                st.session_state.pop("active_measurements", None)
                st.error(f"U-Net inference could not be completed: {exc}")

    # Allow importing an external/ground-truth binary mask when U-Net weights are not yet trained
    with st.expander("Import Existing Binary Mask (Optional — inspect or measure a separately supplied mask)", expanded=not status["available"]):
        mask_file = st.file_uploader(
            "Upload binary mask image (white crack pixels on black background)",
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

    seg = st.session_state.get("active_segmentation")
    if seg is None or st.session_state.get("active_segmentation_hash") != image_hash:
        st.info("Run U-Net segmentation (or import a binary mask above) to view the predicted mask and overlay.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mask-Based Detection", seg["classification_from_mask"])
    conf = seg.get("segmentation_confidence_percent")
    m2.metric("Mean Predicted-Class Probability", f"{conf:.2f}%" if conf is not None else "N/A (External Mask)")
    m3.metric("Crack Pixels", f"{seg['measurements']['crack_pixel_area']:,} px")
    m4.metric("Inference Time", f"{seg['inference_ms']} ms")

    c1, c2, c3, c4 = st.columns(4)
    c1.image(image, caption="Original inspection image", width="stretch")
    c2.image(seg["mask_image"], caption=f"Binary crack mask · {seg.get('output_size', [image.width, image.height])[0]}×{seg.get('output_size', [image.width, image.height])[1]} px", width="stretch")
    c3.image(seg["overlay_image"], caption="Predicted crack overlay", width="stretch")
    if seg.get("confidence_image") is not None:
        c4.image(seg["confidence_image"], caption="Predicted crack probability (not calibrated uncertainty)", width="stretch")
    else:
        c4.info("Probability visualization is unavailable for an imported mask.")
    if seg.get("confidence_visualization_label"):
        st.caption(seg["confidence_visualization_label"])
    elif conf is not None:
        st.caption("The displayed model probability score is not calibrated uncertainty.")

    st.markdown("### Grad-CAM Explainability")
    gc = None
    cache = st.session_state.get("analysis_cache", {})
    active_hash = st.session_state.get("active_image_hash")
    if active_hash:
        for key, payload in cache.items():
            if key.startswith(active_hash + "::"):
                gc = payload.get("gradcam_result", {}).get("heatmap_image")
                break
    if gc is None:
        gc = st.session_state.get("upload_gradcam_overlay") or st.session_state.get("gradcam_overlay")
    if gc is not None:
        st.image(gc, caption="Grad-CAM heatmap (classifier attribution; not a crack mask)", width="stretch")
    else:
        st.info("Grad-CAM unavailable for this inspection.")

    if st.button("Inspect Detailed Measurements", type="primary"):
        on_navigate("Crack Measurements")

    st.markdown("### Generate & Download PDF")
    if st.button("Generate & Download PDF", key="seg_generate_pdf"):
        try:
            from src.inspection.visual_report import render_visual_inspection_pdf
            seg = st.session_state.get("active_segmentation") or {}
            meas = seg.get("measurements") or st.session_state.get("active_measurements") or {}
            record = {
                "inspection_id": "SEG-" + str(int(__import__("time").time())),
                "inspection_date": __import__("datetime").datetime.now().isoformat(),
                "structure_id": "Active Inspection",
                "inspection_location": "Not recorded",
                "model_version": seg.get("model_version"),
                "input_resolution": seg.get("output_size"),
                "probability_threshold": seg.get("threshold"),
                "inference_ms": seg.get("inference_ms"),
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
                "overlay": seg.get("overlay_image"),
                "binary_mask": seg.get("binary_mask"),
                "binary_mask_image": seg.get("mask_image"),
                "probability_visualization": seg.get("confidence_image"),
                "skeleton_visualization": None,
                "width_visualization": None,
            }
            pdf_bytes = render_visual_inspection_pdf(record, {"name": "Active Inspection"}, evidence)
            st.session_state["seg_pdf_bytes"] = pdf_bytes
            st.session_state["seg_pdf_name"] = "inspection_report.pdf"
            st.success("PDF generated in memory.")
        except Exception as exc:
            st.error(f"Could not generate PDF: {exc}")
    pdf_bytes = st.session_state.get("seg_pdf_bytes")
    if pdf_bytes:
        st.download_button("Download PDF report", data=pdf_bytes, file_name=st.session_state.get("seg_pdf_name", "inspection_report.pdf"), mime="application/pdf")
