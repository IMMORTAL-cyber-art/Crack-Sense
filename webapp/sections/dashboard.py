"""Dashboard section for Crack Sense."""

from __future__ import annotations

import streamlit as st

from src.segmentation.inference import get_unet_checkpoint_status
from webapp.utils import get_checkpoint_inventory, get_monitoring_store, load_sample_catalog


def render_dashboard(palette: dict[str, str], on_navigate) -> None:
    """Render the main engineering dashboard."""
    st.markdown(
        """
        <div class="cs-hero">
            <div class="cs-title">CRACK SENSE — Concrete Crack Detection, Segmentation &amp; Monitoring</div>
            <p class="cs-subtitle">
                Segmentation-first U-Net inspection pipeline, pixel &amp; calibrated crack quantification,
                temporal monitoring, preliminary preventive maintenance, and NDT integration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    unet_status = get_unet_checkpoint_status()
    cls_inventory = get_checkpoint_inventory()
    cls_ready = sum(1 for row in cls_inventory if row["available_locally"] or row["release_configured"])
    samples = load_sample_catalog()
    store = get_monitoring_store()
    structures = store.list_structures()
    inspections = store.list_inspections()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Primary U-Net Segmentation", "Ready" if unet_status["available"] else "Pending Weights")
    c2.metric("Benchmark Classifiers", f"{cls_ready} / {len(cls_inventory)} ready")
    c3.metric("Monitored Structures", f"{len(structures)} ({len(inspections)} inspections)")
    c4.metric("Built-in Sample Library", f"{len(samples)} images")

    st.markdown("### Primary Model & Workflow Overview")
    left, right = st.columns([1.25, 1.0])

    with left:
        unet_badge_cls = "cs-badge-ok" if unet_status["available"] else "cs-badge-warn"
        unet_badge_txt = f"READY ({unet_status['size_mb']} MB)" if unet_status["available"] else "WEIGHTS PENDING"
        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-card-label">Primary Visual Model — CrackUNet</div>
                <div class="cs-card-value">{unet_status['model_version']} · {unet_status['model_role']}</div>
                <p style="margin:0.45rem 0;">
                    <span class="cs-badge {unet_badge_cls}">{unet_badge_txt}</span>
                </p>
                <div style="font-size:0.86rem; color:{palette['muted']};">
                    Version: <b>{unet_status['model_version']}</b> |
                    Epoch: <b>{unet_status['epoch']}</b> |
                    Validation-only IoU: <b>{unet_status['val_iou']}</b> |
                    Validation-only Dice: <b>{unet_status['val_dice']}</b><br/>
                    Validation-only Precision: <b>{unet_status['val_precision']}</b> |
                    Validation-only Recall: <b>{unet_status['val_recall']}</b>
                </div>
                <p style="font-size:0.86rem; margin-top:0.55rem;">
                    v2 is the selected candidate; v1 remains the baseline. Validation figures are not test results.<br/>
                    Derives crack presence, area, skeleton length, average/max width, crack count,
                    and crack density directly from predicted segmentation masks without stretching geometry.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        b1, b2, b3 = st.columns(3)
        if b1.button("Upload & Inspect Image", type="primary", width="stretch"):
            on_navigate("Image Upload and Inspection")
        if b2.button("Crack Segmentation", width="stretch"):
            on_navigate("Crack Segmentation")
        if b3.button("Crack Monitoring", width="stretch"):
            on_navigate("Crack Monitoring")

    with right:
        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-card-label">Engineering Boundaries &amp; Honesty</div>
                <ul style="margin:0.4rem 0 0 1.1rem; padding:0; font-size:0.86rem; color:{palette['text']};">
                    <li><b>Supported Formats:</b> JPG, JPEG, PNG, BMP, TIFF, TIF, WEBP with EXIF orientation correction.</li>
                    <li><b>Modality Awareness:</b> Satellite and thermal imagery trigger explicit validation warnings.</li>
                    <li><b>Scale Calibration:</b> Physical mm / mm² reported only with valid scale calibration.</li>
                    <li><b>Depth Boundary:</b> Crack depth is never inferred from ordinary surface photos; requires calibrated NDT (GPR / UPV).</li>
                    <li><b>Classification Benchmark:</b> ResNet-50, MobileNetV2, and EfficientNet-B0 retained for the 1,000-image SDNET2018 comparison.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Retained Classification Benchmark Models")
    cols = st.columns(len(cls_inventory))
    for col, row in zip(cols, cls_inventory):
        with col:
            if row["available_locally"]:
                badge_cls, badge_txt = "cs-badge-ok", f"LOCAL ({row['size_mb']} MB)"
            elif row["release_configured"]:
                badge_cls, badge_txt = "cs-badge-info", "RELEASE CONFIGURED"
            else:
                badge_cls, badge_txt = "cs-badge-warn", "NO WEIGHTS LOCAL"
            st.markdown(
                f"""
                <div class="cs-card">
                    <div class="cs-card-label">{row['architecture']}</div>
                    <div class="cs-card-value">{row['model_name']}</div>
                    <p style="margin:0.45rem 0;"><span class="cs-badge {badge_cls}">{badge_txt}</span></p>
                    <div style="font-size:0.84rem; color:{palette['muted']};">
                        Epoch: <b>{row['epoch']}</b> | Val Acc: <b>{row['val_accuracy']}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
