"""
ORPHANED / DEAD CODE — NOT IMPORTED OR ROUTED BY webapp/app.py.

Retained for historical reference only. The active upload/inspection UI is
webapp/sections/upload_inspection.py. Do not treat this as live UI.

Main Inspection Workspace:
- Upload concrete/dam image OR select built-in sample image
- Select ResNet-50, MobileNetV2, or EfficientNet-B0
- Execute real PyTorch inference + Grad-CAM generation
- Adjust Grad-CAM opacity from 0% to 100% instantaneously without rerunning inference
"""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
import streamlit as st

from src.classification.inference import MODEL_REGISTRY, get_checkpoint_source_status
from webapp.utils import (
    blend_gradcam_overlay,
    compute_image_sha256,
    load_sample_catalog,
    run_classification_and_gradcam,
)


def _load_active_image(samples: list[dict]) -> tuple[Image.Image | None, str | None, dict | None]:
    """Read image either from file uploader or built-in sample library."""
    input_mode = st.radio(
        "Input Source",
        ["Upload Inspection Image", "Built-in Sample Library"],
        horizontal=True,
        key="workspace_input_mode",
    )

    if input_mode == "Upload Inspection Image":
        uploaded_file = st.file_uploader(
            "Upload concrete or dam surface photograph (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
            key="workspace_uploader",
        )
        if uploaded_file is None:
            return None, None, None

        image_bytes = uploaded_file.getvalue()
        image = ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert("RGB")
        orig_w, orig_h = image.size
        # Cap oversized phone camera uploads at 1024 px max side so cloud Grad-CAM blending stays fast
        if max(orig_w, orig_h) > 1024:
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        meta = {
            "source_type": "Uploaded Photograph",
            "filename": uploaded_file.name,
            "source_dataset": "User Upload",
            "is_dam_image": None,
            "verified_class": "Unknown (unverified user image)",
            "resolution": f"{orig_w} × {orig_h} px",
        }
        return image, compute_image_sha256(image_bytes), meta

    if not samples:
        st.warning("No built-in samples found in assets/samples/.")
        return None, None, None

    options = [s["display_name"] for s in samples]
    selected_idx = st.selectbox(
        "Select Sample Concrete Image",
        range(len(options)),
        format_func=lambda idx: options[idx],
        key="workspace_sample_idx",
    )
    sample = samples[selected_idx]
    image_bytes = Path(sample["path"]).read_bytes()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    meta = {
        "source_type": "Built-in Sample Library",
        "filename": sample["filename"],
        "source_dataset": sample["source_dataset"],
        "structure_note": sample.get("structure_note", ""),
        "is_dam_image": sample.get("is_dam_image", False),
        "verified_class": sample.get("verified_class", "Unknown"),
        "source_member": sample.get("source_member", ""),
        "resolution": f"{image.width} × {image.height} px",
    }
    return image, compute_image_sha256(image_bytes), meta


def render_crack_detection_workspace(palette: dict[str, str]) -> None:
    """Render the interactive inspection workspace."""
    st.markdown('<div class="cs-section-header">Crack Detection Workspace</div>', unsafe_allow_html=True)
    st.caption(
        "Automated inspection workflow: Image Load -> Preprocessing (224x224) -> Deep Learning Classification -> Grad-CAM Explainability."
    )

    samples = load_sample_catalog()
    model_names = list(MODEL_REGISTRY.keys())

    top_left, top_right = st.columns([1.4, 1.0])
    with top_left:
        image, image_hash, image_meta = _load_active_image(samples)

    with top_right:
        selected_model = st.selectbox(
            "Select Classification Architecture",
            model_names,
            key="workspace_selected_model",
        )
        auto_rerun_on_model_switch = st.checkbox(
            "Auto-run inference when switching model",
            value=True,
            key="workspace_auto_model_rerun",
            help="When enabled, switching between ResNet-50, MobileNetV2, and EfficientNet-B0 immediately evaluates the active image.",
        )
        run_clicked = st.button(
            "Analyze Concrete Image",
            type="primary",
            width="stretch",
            disabled=(image is None),
        )

    if image is None or image_hash is None or image_meta is None:
        st.info("Upload a PNG/JPG/JPEG image or select a built-in sample image above to start inspection.")
        return

    # Persist current image context in session_state so Grad-CAM Studio shares it seamlessly
    st.session_state["active_image"] = image
    st.session_state["active_image_hash"] = image_hash
    st.session_state["active_image_meta"] = image_meta
    st.session_state["active_model"] = selected_model

    cached_analysis = st.session_state.get("analysis_cache", {})
    cache_key = f"{image_hash}::{selected_model}"
    image_was_analyzed_before = st.session_state.get("last_analyzed_image_hash") == image_hash

    should_run = run_clicked or (
        auto_rerun_on_model_switch
        and image_was_analyzed_before
        and cache_key not in cached_analysis
    )

    if should_run:
        ckpt_status = get_checkpoint_source_status(selected_model)
        spinner_msg = (
            f"Running {selected_model} inference and Grad-CAM attribution..."
            if ckpt_status["available_locally"]
            else f"Downloading {selected_model} checkpoint from GitHub Releases and running inference..."
        )
        try:
            with st.spinner(spinner_msg):
                payload = run_classification_and_gradcam(image, model_name=selected_model)
            cached_analysis[cache_key] = payload
            st.session_state["analysis_cache"] = cached_analysis
            st.session_state["last_analyzed_image_hash"] = image_hash
        except Exception as exc:
            st.error(f"Inference failed for {selected_model}: {exc}")
            return

    active_payload = cached_analysis.get(cache_key)
    if active_payload is not None:
        st.session_state["current_analysis_key"] = cache_key

    col_img, col_res = st.columns([1.05, 1.0])

    with col_img:
        st.markdown("#### Inspection Input")
        st.image(image, caption=f"{image_meta['filename']} ({image_meta['resolution']})", width="stretch")
        with st.expander("Image Provenance & Traceability", expanded=True):
            st.write(f"**Source:** {image_meta['source_type']} — {image_meta['source_dataset']}")
            if image_meta.get("structure_note"):
                st.write(f"**Category Note:** {image_meta['structure_note']}")
            if image_meta.get("source_member"):
                st.write(f"**Original Archive Member:** `{image_meta['source_member']}`")
            st.write(f"**Verified Ground-Truth Label:** {image_meta['verified_class']}")
            if image_meta.get("is_dam_image") is False:
                st.caption("Note: Built-in sample is from SDNET2018 concrete benchmark (not a dam dataset image).")

    with col_res:
        st.markdown("#### Engineering Detection Results")
        if active_payload is None:
            st.info(f"Click **Analyze Concrete Image** to evaluate with **{selected_model}**.")
        else:
            pred = active_payload["prediction_result"]
            is_cracked = pred["prediction"] == "Positive"

            if is_cracked:
                st.error(f"PREDICTION: CRACK DETECTED ({pred['confidence']:.2f}% confidence)")
            else:
                st.success(f"PREDICTION: NO CRACK DETECTED ({pred['confidence']:.2f}% confidence)")

            m1, m2, m3 = st.columns(3)
            m1.metric("Selected Model", pred["model_name"])
            m2.metric("Inference Time", f"{active_payload['inference_ms']} ms")
            m3.metric("Device", pred["device"].upper())

            st.markdown("**Class Probabilities**")
            pos_prob = pred["probabilities"]["Positive"]
            neg_prob = pred["probabilities"]["Negative"]
            st.write(f"Cracked (`Positive`): **{pos_prob:.2f}%**")
            st.progress(max(0.0, min(1.0, pos_prob / 100.0)))
            st.write(f"Non-cracked (`Negative`): **{neg_prob:.2f}%**")
            st.progress(max(0.0, min(1.0, neg_prob / 100.0)))

            st.caption(
                f"Inference Status: Completed at {active_payload['computed_at']} "
                f"| Prediction output is clearly separated from verified ground-truth label."
            )

    if active_payload is None:
        return

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)
    st.markdown("### Interactive Grad-CAM Visualisation")
    st.caption(
        "Adjust the opacity slider below (0% = Original Image, 50% = Equal Blend, 100% = Full Heatmap). "
        "Overlay updates immediately in memory without rerunning model inference or Grad-CAM."
    )

    opacity_pct = st.slider(
        "Grad-CAM Overlay Opacity (%)",
        min_value=0,
        max_value=100,
        value=45,
        step=1,
        key="gradcam_opacity_slider",
    )

    heatmap_img = active_payload["gradcam_result"]["heatmap_image"]
    live_overlay_img = blend_gradcam_overlay(image, heatmap_img, opacity_pct)

    g1, g2, g3 = st.columns(3)
    with g1:
        st.image(image, caption="Original Image (0% heatmap)", width="stretch")
    with g2:
        st.image(heatmap_img, caption=f"{selected_model} — Grad-CAM Heatmap (100%)", width="stretch")
    with g3:
        st.image(
            live_overlay_img,
            caption=f"{selected_model} — Live Overlay ({opacity_pct}% opacity)",
            width="stretch",
        )

    st.caption(
        f"Grad-CAM computed once at {active_payload['computed_at']} ({active_payload['gradcam_ms']} ms) "
        f"for predicted class '{active_payload['gradcam_result']['prediction']}'. "
        "Note: Grad-CAM highlights classification attribution regions and is NOT a pixel-level crack segmentation mask."
    )
