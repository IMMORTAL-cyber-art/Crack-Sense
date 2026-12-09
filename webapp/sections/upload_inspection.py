"""Image Upload and Inspection section: multi-format ingestion, modality tags, and optional classifier + Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.classification.inference import MODEL_REGISTRY, get_checkpoint_source_status
from src.imaging import (
    LIGHTING_CONDITIONS,
    MODALITY_OPTIONS,
    ImageValidationError,
    load_and_validate_image,
)
from webapp.utils import (
    blend_gradcam_overlay,
    is_torchvision_available,
    load_sample_catalog,
    run_classification_and_gradcam,
)


def render_upload_and_inspection(palette: dict[str, str], on_navigate) -> None:
    """Render multi-format image upload, metadata tagging, and optional classifier + Grad-CAM preview."""
    st.markdown('<div class="cs-section-header">Image Upload and Inspection</div>', unsafe_allow_html=True)
    st.caption(
        "Supports JPG, JPEG, PNG, BMP, TIFF, TIF, and WEBP. Preserves the original image, corrects EXIF orientation, "
        "records modality/lighting metadata, and prepares geometry-preserving inputs for segmentation."
    )

    with st.expander("Upload & Modality Guidelines", expanded=False):
        st.markdown(
            "- **Recommended for RGB models:** Smartphone, DSLR, or sharp close-range concrete photographs.\n"
            "- **Drone / UAV photos:** Provide Ground Sample Distance (GSD) calibration in **Crack Measurements** before reading physical units.\n"
            "- **Satellite & Thermal images:** Accepted with metadata logging and explicit validation warnings; RGB concrete models are not validated on these modalities.\n"
            "- **Geometry preservation:** Images are never stretched during U-Net preprocessing; aspect ratio is preserved via letterboxing."
        )

    c_src, c_meta = st.columns([1.3, 1.0])
    with c_meta:
        modality = st.selectbox("Image Source Modality", MODALITY_OPTIONS, key="upload_modality")
        lighting = st.selectbox("Lighting Condition", LIGHTING_CONDITIONS, key="upload_lighting")

    loaded = None
    sample_info = None
    with c_src:
        input_mode = st.radio(
            "Input Source",
            ["Upload Inspection Image", "Built-in Sample Library"],
            horizontal=True,
            key="upload_input_mode",
        )
        if input_mode == "Upload Inspection Image":
            uploaded = st.file_uploader(
                "Upload concrete inspection image (JPG, JPEG, PNG, BMP, TIFF, TIF, WEBP)",
                type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
                key="upload_file_widget",
            )
            if uploaded is not None:
                try:
                    loaded = load_and_validate_image(
                        uploaded.getvalue(),
                        filename=uploaded.name,
                        modality=modality,
                        lighting_condition=lighting,
                    )
                except ImageValidationError as exc:
                    st.error(f"Image validation failed: {exc}")
                    return
        else:
            samples = load_sample_catalog()
            if not samples:
                st.warning("No built-in samples found in `assets/samples/`.")
                return
            idx = st.selectbox(
                "Select Built-in Concrete Sample",
                range(len(samples)),
                format_func=lambda i: samples[i]["display_name"],
                key="upload_sample_idx",
            )
            sample_info = samples[idx]
            try:
                loaded = load_and_validate_image(
                    Path(sample_info["path"]),
                    filename=sample_info["filename"],
                    modality=modality,
                    lighting_condition=lighting,
                )
            except ImageValidationError as exc:
                st.error(f"Could not load sample image: {exc}")
                return

    if loaded is None:
        st.info("Upload an image or select a built-in sample above to begin inspection.")
        return

    meta = dict(loaded.metadata)
    if sample_info:
        meta["source_type"] = "Built-in Sample Library"
        meta["source_dataset"] = sample_info.get("source_dataset", "SDNET2018")
        meta["verified_class"] = sample_info.get("verified_class", "Unknown")
        meta["structure_note"] = sample_info.get("structure_note", "")
    else:
        meta["source_type"] = "User Upload"
        meta["source_dataset"] = "Field / User Upload"
        meta["verified_class"] = "Unlabeled"

    # Keep the complete source image for segmentation/mask restoration. Use the
    # bounded working copy for classifier preview operations on unusually large inputs.
    st.session_state["active_image"] = loaded.source_image
    st.session_state["active_image_hash"] = loaded.sha256
    st.session_state["active_image_meta"] = meta

    for w in loaded.modality_warnings:
        st.warning(w)
    if loaded.downsampled_for_memory:
        st.info(
            f"Large image ({loaded.original_width} × {loaded.original_height} px). The classifier preview uses a "
            f"{loaded.original_image.width} × {loaded.original_image.height} px working copy; segmentation uses the full-resolution source image."
        )

    col_prev, col_info = st.columns([1.15, 1.0])
    with col_prev:
        st.image(
            loaded.original_image,
            caption=f"{loaded.filename} — {loaded.original_width} × {loaded.original_height} px ({loaded.image_format})",
            width="stretch",
        )

    with col_info:
        st.markdown("#### Preserved Image Metadata")
        st.write(f"**Filename:** `{loaded.filename}`")
        st.write(f"**Format / Mode:** {loaded.image_format} (original mode `{loaded.original_mode}`)")
        st.write(f"**Resolution:** {loaded.original_width} × {loaded.original_height} px")
        st.write(f"**EXIF Orientation Corrected:** {'Yes' if loaded.exif_orientation_applied else 'No'}")
        st.write(f"**Modality:** {loaded.modality}")
        st.write(f"**Lighting:** {loaded.lighting_condition}")
        if sample_info:
            st.write(f"**Sample Ground-Truth Label:** {sample_info.get('verified_class', 'Unknown')}")

        st.markdown("---")
        b1, b2 = st.columns(2)
        if b1.button("Proceed to Crack Segmentation", type="primary", width="stretch"):
            on_navigate("Crack Segmentation")
        if b2.button("Go to Crack Measurements", width="stretch"):
            on_navigate("Crack Measurements")

    st.markdown("---")
    with st.expander("Optional Reference Classifier & Grad-CAM Explainability (Benchmark Models)", expanded=False):
        if not is_torchvision_available():
            st.info(
                "`torchvision` is not installed in this Python environment. Install `torchvision` to run "
                "ResNet-50 / MobileNetV2 / EfficientNet-B0 classification and Grad-CAM."
            )
            return

        model_names = list(MODEL_REGISTRY.keys())
        sel_model = st.selectbox("Select Benchmark Classifier", model_names, key="cls_ref_model")
        status = get_checkpoint_source_status(sel_model)
        checkpoint_ready = status["available_locally"] or status["release_configured"]
        if status["status"] == "missing":
            st.warning(
                f"No local checkpoint or Release URL configured for **{sel_model}**. "
                "Place the `.pth` checkpoint in `models/` or configure `CRACKSENSE_RELEASE_BASE_URL`."
            )
        if st.button(f"Run {sel_model} + Grad-CAM", key="run_ref_cls_btn", disabled=not checkpoint_ready, width="stretch"):
            try:
                with st.spinner(f"Running {sel_model} inference and Grad-CAM..."):
                    payload = run_classification_and_gradcam(loaded.original_image, model_name=sel_model)
                cache = st.session_state.get("analysis_cache", {})
                cache_key = f"{loaded.sha256}::{sel_model}"
                cache[cache_key] = payload
                st.session_state["analysis_cache"] = cache
                st.session_state["current_analysis_key"] = cache_key
                st.session_state["active_model"] = sel_model
            except Exception as exc:
                st.error(f"Classifier inference failed for {sel_model}: {exc}")

        cache_key = f"{loaded.sha256}::{sel_model}"
        active_payload = st.session_state.get("analysis_cache", {}).get(cache_key)
        if active_payload:
            pred = active_payload["prediction_result"]
            st.write(
                f"**Model:** {pred['model_name']} | **Predicted class:** {pred['predicted_class']} "
                f"({pred['confidence']:.2f}% confidence) | **Inference time:** {active_payload['inference_ms']} ms "
                f"| **Device:** {str(pred.get('device', 'N/A')).upper()}"
            )
            opacity = st.slider("Grad-CAM Overlay Opacity (%)", 0, 100, 45, key="upload_gradcam_opacity")
            overlay = blend_gradcam_overlay(loaded.original_image, active_payload["gradcam_result"]["heatmap_image"], opacity)
            g1, g2 = st.columns(2)
            g1.image(active_payload["gradcam_result"]["heatmap_image"], caption=f"{sel_model} — Grad-CAM Heatmap", width="stretch")
            g2.image(overlay, caption=f"{sel_model} — Grad-CAM Overlay ({opacity}%)", width="stretch")
            st.caption(
                "Grad-CAM is a classification-attribution heatmap for the selected classifier. "
                "It is NOT a pixel-level crack mask and is distinct from U-Net segmentation output."
            )
