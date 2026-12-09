"""
ORPHANED / DEAD CODE — NOT IMPORTED OR ROUTED BY webapp/app.py.

Retained for historical reference only. The active dashboard is
webapp/sections/dashboard.py (render_dashboard). Do not treat this as live UI.

Home / Overview Dashboard section for CrackSense.
"""

import streamlit as st

from webapp.utils import get_checkpoint_inventory, load_sample_catalog
from src.segmentation.unet import is_segmentation_available


def render_home_dashboard(palette: dict[str, str], on_navigate) -> None:
    """Render the main engineering dashboard landing page."""
    st.markdown(
        """
        <div class="cs-hero">
            <div class="cs-title">CRACK SENSE — Dam &amp; Concrete Structural Inspection AI</div>
            <p class="cs-subtitle">
                Explainable deep learning framework for automated crack detection, Grad-CAM visual attribution,
                segmentation preparation, and structural inspection decision support.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    inventory = get_checkpoint_inventory()
    ready_count = sum(1 for row in inventory if row["available_locally"] or row["release_configured"])
    samples = load_sample_catalog()
    seg_ready = is_segmentation_available()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Classification Models Ready", f"{ready_count} / {len(inventory)}")
    c2.metric("Sample Image Library", f"{len(samples)} images")
    c3.metric("Grad-CAM XAI Engine", "Operational")
    c4.metric("U-Net Segmentation", "Ready" if seg_ready else "Pending Weights")

    st.markdown("### Trained Classification Models (METU Concrete Dataset)")
    st.caption(
        "Validation metrics below are read directly from verified checkpoint metadata trained on the METU concrete surface dataset (not dam-specific imagery)."
    )

    cols = st.columns(len(inventory))
    for col, row in zip(cols, inventory):
        with col:
            if row["available_locally"]:
                badge_cls = "cs-badge-ok"
                badge_txt = f"READY ({row['size_mb']} MB)"
            elif row["release_configured"]:
                badge_cls = "cs-badge-info"
                badge_txt = "GITHUB RELEASE READY"
            else:
                badge_cls = "cs-badge-warn"
                badge_txt = "RELEASE URL NEEDED"
            st.markdown(
                f"""
                <div class="cs-card">
                    <div class="cs-card-label">{row['architecture']}</div>
                    <div class="cs-card-value">{row['model_name']}</div>
                    <p style="margin:0.45rem 0;">
                        <span class="cs-badge {badge_cls}">{badge_txt}</span>
                    </p>
                    <div style="font-size:0.86rem; color:{palette['muted']};">
                        Saved Epoch: <b>{row['epoch']}</b><br/>
                        METU Val Accuracy: <b>{row['val_accuracy']}</b><br/>
                        METU Val Loss: <b>{row['val_loss']}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Quick Launch & Module Status")
    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-card-label">Primary Exhibition Workflow</div>
                <p style="margin:0.4rem 0 0.8rem 0;">
                    Open the <b>Crack Detection Workspace</b> to upload an inspection photo or load a sample image,
                    switch between <b>ResNet-50</b>, <b>MobileNetV2</b>, and <b>EfficientNet-B0</b>, and interactively
                    adjust the <b>0%–100% Grad-CAM opacity slider</b> in real time.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        if b1.button("Open Crack Detection Workspace", type="primary", width="stretch"):
            on_navigate("Crack Detection Workspace")
        if b2.button("Open Explainable AI Studio", width="stretch"):
            on_navigate("Explainable AI / Grad-CAM Studio")

    with col_right:
        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-card-label">Framework Capability Boundaries</div>
                <ul style="margin:0.4rem 0 0 1.1rem; padding:0; font-size:0.88rem; color:{palette['text']};">
                    <li><b>Binary Crack Detection:</b> Real PyTorch inference (3 models)</li>
                    <li><b>Grad-CAM Attribution:</b> Real activation gradients + live opacity slider</li>
                    <li><b>1,000-Image Benchmark:</b> Configurable script prepared (<code>src/experiments/benchmark_1000.py</code>)</li>
                    <li><b>U-Net Segmentation:</b> CrackUNet-v2-384 selected candidate; v1 retained baseline</li>
                    <li><b>NDT / Sensor &amp; PDF Report:</b> Scheduled in Phases 4–5</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
