"""
ORPHANED / DEAD CODE — NOT IMPORTED OR ROUTED BY webapp/app.py.

Retained for historical reference only. The active Grad-CAM preview lives in
webapp/sections/upload_inspection.py. Do not treat this as live UI.

Dedicated Explainable AI / Grad-CAM Studio section.
Shares cached Grad-CAM activations from session_state and supports live 0-100%
opacity blending without re-executing inference.
"""

import streamlit as st

from src.classification.inference import MODEL_REGISTRY
from webapp.utils import blend_gradcam_overlay, run_classification_and_gradcam


TARGET_LAYERS = {
    "ResNet-50": "model.layer4[-1] (final residual bottleneck block)",
    "MobileNetV2": "model.features[-1] (final 1x1 inverted-residual conv)",
    "EfficientNet-B0": "model.features[-1] (final MBConv stage conv)",
}


def render_gradcam_studio(palette: dict[str, str], on_navigate) -> None:
    """Render the dedicated Grad-CAM studio."""
    st.markdown('<div class="cs-section-header">Explainable AI / Grad-CAM Studio</div>', unsafe_allow_html=True)
    st.caption(
        "Inspect spatial activation maps generated from real convolutional feature maps and class-specific gradients."
    )

    image = st.session_state.get("active_image")
    image_hash = st.session_state.get("active_image_hash")
    image_meta = st.session_state.get("active_image_meta")

    if image is None or image_hash is None:
        st.info("No active inspection image selected yet. Load or upload an image in the Crack Detection Workspace first.")
        if st.button("Go to Crack Detection Workspace", type="primary"):
            on_navigate("Crack Detection Workspace")
        return

    model_names = list(MODEL_REGISTRY.keys())
    default_model = st.session_state.get("active_model", model_names[0])
    studio_model = st.selectbox(
        "Architecture to Explain",
        model_names,
        index=model_names.index(default_model) if default_model in model_names else 0,
        key="studio_selected_model",
    )

    cached_analysis = st.session_state.get("analysis_cache", {})
    cache_key = f"{image_hash}::{studio_model}"

    if cache_key not in cached_analysis:
        if st.button(f"Generate Grad-CAM for {studio_model}", type="primary"):
            with st.spinner(f"Computing {studio_model} inference & Grad-CAM..."):
                payload = run_classification_and_gradcam(image, model_name=studio_model)
            cached_analysis[cache_key] = payload
            st.session_state["analysis_cache"] = cached_analysis
            st.session_state["last_analyzed_image_hash"] = image_hash
        else:
            st.warning(f"Analysis for {studio_model} has not been computed for this image yet.")
            return

    payload = cached_analysis[cache_key]
    pred = payload["prediction_result"]
    gradcam = payload["gradcam_result"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Explained Class", f"{pred['predicted_class']} ({pred['prediction']})")
    c2.metric("Model Confidence", f"{pred['confidence']:.2f}%")
    c3.metric("Grad-CAM Timestamp", payload["computed_at"])

    st.caption(
        f"**Target Layer:** `{TARGET_LAYERS.get(studio_model, 'Final Conv Layer')}` | "
        f"**Image:** {image_meta.get('filename', 'Active Image')}"
    )

    opacity_pct = st.slider(
        "Interactive Heatmap Opacity (%)",
        min_value=0,
        max_value=100,
        value=st.session_state.get("gradcam_opacity_slider", 45),
        step=1,
        key="studio_opacity_slider",
    )
    live_overlay = blend_gradcam_overlay(image, gradcam["heatmap_image"], opacity_pct)

    tab_side, tab_orig, tab_heat, tab_over = st.tabs(
        ["Side-by-Side Comparison", "Original Image", "Grad-CAM Heatmap (100%)", f"Live Overlay ({opacity_pct}%)"]
    )

    with tab_side:
        s1, s2, s3 = st.columns(3)
        s1.image(image, caption="Original (0%)", width="stretch")
        s2.image(gradcam["heatmap_image"], caption="Grad-CAM Heatmap (100%)", width="stretch")
        s3.image(live_overlay, caption=f"Interactive Overlay ({opacity_pct}%)", width="stretch")

    with tab_orig:
        st.image(image, caption="Original Input Image", width="stretch")
    with tab_heat:
        st.image(gradcam["heatmap_image"], caption=f"{studio_model} Grad-CAM Heatmap", width="stretch")
    with tab_over:
        st.image(live_overlay, caption=f"{studio_model} Blended Overlay ({opacity_pct}%)", width="stretch")

    st.info(
        "**Engineering Interpretation Note:** Grad-CAM highlights regions of the input image that most influenced the "
        "CNN's classification logit. Warm colours (red/yellow) indicate high attribution, whereas cool colours (blue) "
        "indicate low attribution. Grad-CAM is an explainability tool and **must not be treated as pixel-level crack segmentation**."
    )
