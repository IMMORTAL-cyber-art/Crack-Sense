"""Image Upload and Inspection section - Drag-drop upload, preview, configuration, and results."""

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

THERMAL_CAMERA_OPTIONS = [
    "Not recorded",
    "Uncooled microbolometer (handheld/smartphone)",
    "Cooled infrared camera",
    "Radiometric thermal camera",
    "Other / custom",
]
THERMAL_PALETTE_OPTIONS = [
    "Not recorded",
    "Grayscale (white-hot)",
    "Grayscale (black-hot)",
    "Iron / ironbow",
    "Rainbow",
    "Custom / other",
]
THERMAL_SCALE_OPTIONS = [
    "Not recorded (relative / false-colour only)",
    "Radiometric temperatures embedded (°C)",
    "Radiometric temperatures embedded (°F)",
]


def _render_modality_fields() -> tuple[str, str, dict[str, str]]:
    """Render modality selector; Lighting Condition, or thermal acquisition metadata for Thermal."""
    col_mod, col_acq = st.columns(2)
    with col_mod:
        modality = st.selectbox("Image Source Modality", MODALITY_OPTIONS, key="upload_modality")
    thermal_meta: dict[str, str] = {}
    if modality == "Thermal Inspection":
        with col_acq:
            thermal_meta["camera"] = st.selectbox(
                "Thermal Camera / Sensor", THERMAL_CAMERA_OPTIONS, key="upload_thermal_camera"
            )
        col_pal, col_scale = st.columns(2)
        with col_pal:
            thermal_meta["palette"] = st.selectbox(
                "Thermal Colour Palette", THERMAL_PALETTE_OPTIONS, key="upload_thermal_palette"
            )
        with col_scale:
            thermal_meta["temperature_scale"] = st.selectbox(
                "Temperature Scale", THERMAL_SCALE_OPTIONS, key="upload_thermal_scale"
            )
        lighting = "Thermal (not applicable)"
    else:
        with col_acq:
            lighting = st.selectbox("Lighting Condition", LIGHTING_CONDITIONS, key="upload_lighting")
    return modality, lighting, thermal_meta


def render_thermal_validation_status(palette: dict[str, str]) -> None:
    """Show per-stage thermal validation status. Statuses reflect automated tests run on this codebase."""
    rows = [
        (
            "Thermal image upload & preview",
            "Tested",
            palette["success"],
            "Loader accepts thermal-style images and the preview renders (automated test with a synthetic thermal-style image).",
        ),
        (
            "Image preprocessing",
            "Tested",
            palette["success"],
            "Letterbox + normalization preprocessing produces a finite (1, 3, 384, 384) model-ready tensor (automated test).",
        ),
        (
            "RGB model inference compatibility",
            "Compatibility only",
            palette["warning"],
            "The RGB U-Net executes on preprocessed thermal-style input in tests. That is pipeline compatibility only: in-app RGB inference is blocked for thermal images so RGB output is never presented as thermal crack detection.",
        ),
        (
            "Thermal crack detection (scientific validation)",
            "Not validated",
            palette["danger"],
            "No thermal-specific validated model and no thermal ground-truth dataset are available. Thermal crack detection accuracy must not be claimed.",
        ),
    ]
    lines = [
        '<div class="cs-card">',
        '<div class="cs-card-header"><div><div class="cs-card-title">Thermal Validation Status</div>'
        '<div class="cs-card-subtitle">Per-stage status for Thermal Inspection images</div></div></div>',
    ]
    for stage, status, color, desc in rows:
        lines.append(
            f'<div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; '
            f'padding: 0.6rem 0; border-top: 1px solid {palette["border"]}; flex-wrap: wrap;">'
            f'<div style="flex: 1; min-width: 220px;"><div style="font-weight: 600; font-size: 0.9rem; color: {palette["text"]};">{stage}</div>'
            f'<div style="font-size: 0.8rem; color: {palette["text_secondary"]}; margin-top: 0.15rem;">{desc}</div></div>'
            f'<span style="font-weight: 700; font-size: 0.8rem; color: {color}; white-space: nowrap;">{status}</span></div>'
        )
    lines.append("</div>")
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def render_upload_and_inspection(palette: dict[str, str], on_navigate) -> None:
    """Render multi-format image upload, metadata tagging, and optional classifier + Grad-CAM preview."""
    # Page header
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Load concrete surface images, configure inspection parameters, and run preliminary classification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Modality warnings reference
    modality_warnings = {
        "Thermal Inspection": "LIMITATION: Thermal/infrared imagery is NOT validated for RGB-trained concrete crack models. Thermal anomalies reflect temperature gradients, not necessarily surface crack geometry.",
    }

    # Compatibility: sessions saved with a now-removed modality fall back to the default.
    if st.session_state.get("upload_modality") not in MODALITY_OPTIONS:
        st.session_state["upload_modality"] = MODALITY_OPTIONS[0]

    # Input Source Selection
    st.markdown('<div class="cs-section-header">Input Source</div>', unsafe_allow_html=True)
    
    input_mode = st.radio(
        "Select input method",
        ["Upload Inspection Image", "Built-in Sample Library"],
        horizontal=True,
        key="upload_input_mode",
        label_visibility="collapsed",
    )

    loaded = None
    sample_info = None

    if input_mode == "Upload Inspection Image":
        # Drag-drop upload area
        st.markdown(
            f"""
            <div class="cs-upload-area" id="upload-area">
                <svg class="cs-upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>
                </svg>
                <div class="cs-upload-text">Drag and drop image here, or click to browse</div>
                <div class="cs-upload-hint">JPG, JPEG, PNG, BMP, TIFF, TIF, WEBP · Max 50 MB · Max 64 MP</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Upload concrete inspection image",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
            key="upload_file_widget",
            label_visibility="collapsed",
        )

        if uploaded is not None:
            # Modality and lighting/thermal-acquisition selection (shown after upload)
            modality, lighting, thermal_meta = _render_modality_fields()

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
            # Show modality/lighting (or thermal metadata) selectors even before upload
            modality, lighting, thermal_meta = _render_modality_fields()
            if modality == "Thermal Inspection":
                render_thermal_validation_status(palette)
            st.info("Upload an image to begin inspection.")

    else:
        # Built-in Sample Library
        samples = load_sample_catalog()
        if not samples:
            st.warning("No built-in samples found in `assets/samples/`.")
            return

        # Modality and lighting/thermal-acquisition selection
        modality, lighting, thermal_meta = _render_modality_fields()

        # Sample selection with preview
        sample_options = [f"{s['display_name']} — {s.get('source_dataset', 'Unknown')}" for s in samples]
        idx = st.selectbox(
            "Select Built-in Concrete Sample",
            range(len(samples)),
            format_func=lambda i: sample_options[i],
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
        return

    # Build metadata
    meta = dict(loaded.metadata)
    if sample_info:
        meta["source_type"] = "Built-in Sample Library"
        meta["source_dataset"] = sample_info.get("source_dataset", "SDNET2018")
        meta["verified_class"] = sample_info.get("verified_class", "Unknown")
        meta["structure_note"] = sample_info.get("structure_note", "")
    else:
        meta["source_type"] = "User Upload"
        meta["verified_class"] = "Unlabeled"

    if loaded.modality == "Thermal Inspection":
        meta["thermal_camera"] = thermal_meta.get("camera", "Not recorded")
        meta["thermal_palette"] = thermal_meta.get("palette", "Not recorded")
        meta["thermal_temperature_scale"] = thermal_meta.get("temperature_scale", "Not recorded")

    # Store in session state
    st.session_state["active_image"] = loaded.source_image
    st.session_state["active_image_hash"] = loaded.sha256
    st.session_state["active_image_meta"] = meta

    # Display modality warnings
    for w in loaded.modality_warnings:
        st.warning(w)

    if loaded.modality == "Thermal Inspection":
        render_thermal_validation_status(palette)

    if loaded.downsampled_for_memory:
        st.info(
            f"Large image ({loaded.original_width} × {loaded.original_height} px). "
            f"Preview uses {loaded.original_image.width} × {loaded.original_image.height} px; "
            f"segmentation uses full-resolution source."
        )

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Main layout: Preview + Metadata + Actions
    col_preview, col_details = st.columns([1.2, 1])

    with col_preview:
        st.markdown('<div class="cs-subsection-header">Image Preview</div>', unsafe_allow_html=True)
        st.image(
            loaded.original_image,
            caption=f"{loaded.filename} — {loaded.original_width} × {loaded.original_height} px ({loaded.image_format})",
            width="stretch",
        )

    with col_details:
        st.markdown('<div class="cs-subsection-header">Image Metadata</div>', unsafe_allow_html=True)
        
        # Default to an HTML comment (never an empty line, which would end the Markdown HTML block)
        gt_row_html = "<!-- -->"
        if sample_info:
            gt_row_html = (
                '<div><span style="color: ' + palette["muted"] + '; font-size: 0.8rem;">Ground-Truth Label</span><br>'
                + '<span style="font-weight: 500;">' + str(sample_info.get("verified_class", "Unknown")) + "</span></div>"
            )
        if loaded.modality == "Thermal Inspection":
            thermal_rows = "".join(
                '<div><span style="color: ' + palette["muted"] + '; font-size: 0.8rem;">' + label + '</span><br>'
                + '<span style="font-weight: 500;">' + str(value) + "</span></div>"
                for label, value in (
                    ("Thermal Camera / Sensor", meta.get("thermal_camera", "Not recorded")),
                    ("Thermal Colour Palette", meta.get("thermal_palette", "Not recorded")),
                    ("Temperature Scale", meta.get("thermal_temperature_scale", "Not recorded")),
                )
            )
            gt_row_html = thermal_rows if gt_row_html == "<!-- -->" else gt_row_html + thermal_rows

        st.markdown(
            f"""
            <div class="cs-card">
                <div style="display: grid; gap: 0.75rem;">
                    <div><span style="color: {palette['muted']}; font-size: 0.8rem;">Filename</span><br><span style="font-weight: 500; font-family: monospace; font-size: 0.85rem;">{loaded.filename}</span></div>
                    <div><span style="color: {palette['muted']}; font-size: 0.8rem;">Format / Mode</span><br><span style="font-weight: 500;">{loaded.image_format} (original: {loaded.original_mode})</span></div>
                    <div><span style="color: {palette['muted']}; font-size: 0.8rem;">Resolution</span><br><span style="font-weight: 500;">{loaded.original_width} × {loaded.original_height} px</span></div>
                    <div><span style="color: {palette['muted']}; font-size: 0.8rem;">EXIF Orientation</span><br><span style="font-weight: 500;">{'Corrected' if loaded.exif_orientation_applied else 'Not applied'}</span></div>
                    <div><span style="color: {palette['muted']}; font-size: 0.8rem;">Modality</span><br><span style="font-weight: 500;">{loaded.modality}</span></div>
                    <div><span style="color: {palette['muted']}; font-size: 0.8rem;">Lighting</span><br><span style="font-weight: 500;">{loaded.lighting_condition}</span></div>
                    {gt_row_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Modality-specific warning display
        if modality in modality_warnings:
            st.markdown(
                f"""
                <div class="cs-card" style="border-color: {palette['warning_border']}; background: {palette['warning_bg']};">
                    <div style="display: flex; gap: 0.5rem; align-items: flex-start;">
                        <span style="color: {palette['warning']}; font-size: 1.1rem; margin-top: 0.1rem;">⚠</span>
                        <div style="font-size: 0.8rem; color: {palette['warning']};">{modality_warnings[modality]}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Action buttons
        st.markdown('<div class="cs-subsection-header">Proceed</div>', unsafe_allow_html=True)
        
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Run Segmentation", type="primary", use_container_width=True):
                on_navigate("Crack Segmentation")
        with col_b:
            if st.button("View Measurements", use_container_width=True):
                on_navigate("Crack Measurements")

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Optional Reference Classifier & Grad-CAM
    with st.expander("Optional Reference Classifier & Grad-CAM (Benchmark Models)", expanded=False):
        if not is_torchvision_available():
            st.info(
                "`torchvision` is not installed. Install `torchvision` to run "
                "ResNet-50 / MobileNetV2 / EfficientNet-B0 classification and Grad-CAM."
            )
        else:
            model_names = list(MODEL_REGISTRY.keys())
            sel_model = st.selectbox("Select Benchmark Classifier", model_names, key="cls_ref_model")
            status = get_checkpoint_source_status(sel_model)
            checkpoint_ready = status["available_locally"] or status["release_configured"]

            if status["status"] == "missing":
                st.warning(
                    f"No local checkpoint or Release URL configured for **{sel_model}**. "
                    "Place the `.pth` checkpoint in `models/` or configure `CRACKSENSE_RELEASE_BASE_URL`."
                )

            if loaded.modality == "Thermal Inspection":
                st.warning(
                    "RGB classifier + Grad-CAM inference is disabled for Thermal Inspection images. "
                    "The RGB-trained models are not validated for thermal crack detection; see Thermal Validation Status above."
                )

            col_run, col_spacer = st.columns([1, 3])
            with col_run:
                if st.button(f"Run {sel_model} + Grad-CAM", disabled=not checkpoint_ready or loaded.modality == "Thermal Inspection", use_container_width=True, key="run_ref_cls_btn"):
                    try:
                        with st.spinner(f"Running {sel_model} inference and Grad-CAM..."):
                            payload = run_classification_and_gradcam(loaded.original_image, model_name=sel_model)
                        cache = st.session_state.get("analysis_cache", {})
                        cache_key = f"{loaded.sha256}::{sel_model}"
                        cache[cache_key] = payload
                        st.session_state["analysis_cache"] = cache
                        st.session_state["current_analysis_key"] = cache_key
                        st.session_state["active_model"] = sel_model
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Classifier inference failed for {sel_model}: {exc}")

            # Display results if available (never for thermal images: RGB output is not thermal detection)
            cache_key = f"{loaded.sha256}::{sel_model}"
            active_payload = st.session_state.get("analysis_cache", {}).get(cache_key)
            
            if active_payload and loaded.modality != "Thermal Inspection":
                pred = active_payload["prediction_result"]
                
                st.markdown('<div class="cs-subsection-header">Classification Result</div>', unsafe_allow_html=True)
                
                is_cracked = pred["prediction"] == "Positive"
                status_color = palette['danger'] if is_cracked else palette['success']
                status_bg = palette['danger_bg'] if is_cracked else palette['success_bg']
                status_border = palette['danger_border'] if is_cracked else palette['success_border']
                
                st.markdown(
                    f"""
                    <div class="cs-card" style="border-color: {status_border}; background: {status_bg};">
                        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;">
                            <div>
                                <div style="font-size: 1.1rem; font-weight: 700; color: {status_color};">
                                    {'CRACK DETECTED' if is_cracked else 'NO CRACK DETECTED'}
                                </div>
                                <div style="font-size: 0.85rem; color: {palette['text_secondary']}; margin-top: 0.25rem;">
                                    {pred['confidence']:.2f}% confidence · {pred['model_name']} · {pred['device'].upper()}
                                </div>
                            </div>
                            <div style="display: flex; gap: 1rem; font-size: 0.8rem;">
                                <div><span style="color: {palette['muted']};">Inference:</span> <span style="font-weight: 500;">{active_payload['inference_ms']} ms</span></div>
                                <div><span style="color: {palette['muted']};">Grad-CAM:</span> <span style="font-weight: 500;">{active_payload['gradcam_ms']} ms</span></div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Class probabilities
                col_p1, col_p2 = st.columns(2)
                pos_prob = pred["probabilities"]["Positive"]
                neg_prob = pred["probabilities"]["Negative"]
                
                with col_p1:
                    st.markdown(f"**Cracked (Positive): {pos_prob:.2f}%**")
                    st.progress(max(0.0, min(1.0, pos_prob / 100.0)))
                with col_p2:
                    st.markdown(f"**Non-cracked (Negative): {neg_prob:.2f}%**")
                    st.progress(max(0.0, min(1.0, neg_prob / 100.0)))

                st.caption(f"Completed at {active_payload['computed_at']} | Prediction output separated from verified ground-truth label.")

                # Grad-CAM Visualization
                st.markdown('<div class="cs-subsection-header">Grad-CAM Visualization</div>', unsafe_allow_html=True)
                st.caption("Adjust opacity: 0% = Original, 50% = Equal blend, 100% = Full heatmap")
                
                opacity = st.slider("Overlay Opacity (%)", 0, 100, 45, key="upload_gradcam_opacity")
                overlay = blend_gradcam_overlay(loaded.original_image, active_payload["gradcam_result"]["heatmap_image"], opacity)
                
                g1, g2, g3 = st.columns(3)
                with g1:
                    st.image(loaded.original_image, caption="Original (0%)", width="stretch")
                with g2:
                    st.image(active_payload["gradcam_result"]["heatmap_image"], caption=f"{sel_model} Grad-CAM (100%)", width="stretch")
                with g3:
                    st.image(overlay, caption=f"Overlay ({opacity}%)", width="stretch")

                st.caption(
                    "Grad-CAM highlights classification-attribution regions for the selected classifier. "
                    "It is NOT a pixel-level crack mask and is distinct from U-Net segmentation output."
                )