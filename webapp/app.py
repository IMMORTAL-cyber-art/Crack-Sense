"""
Crack Sense — Main Streamlit Entry Point.
10-section modular UI for concrete crack detection, U-Net segmentation,
measurement calibration, crack monitoring, preventive maintenance, NDT integration,
benchmarking, inspection history, and reporting.
"""

from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation.inference import get_unet_checkpoint_status
from webapp.sections.dashboard import render_dashboard
from webapp.sections.history_view import render_inspection_history
from webapp.sections.maintenance_view import render_preventive_maintenance
from webapp.sections.measurements_view import render_crack_measurements
from webapp.sections.model_performance import render_model_performance
from webapp.sections.monitoring_view import render_crack_monitoring
from webapp.sections.ndt_view import render_ndt_testing
from webapp.sections.reports_view import render_reports
from webapp.sections.segmentation_view import render_crack_segmentation
from webapp.sections.upload_inspection import render_upload_and_inspection
from webapp.styles import apply_theme
from webapp.utils import get_checkpoint_inventory


st.set_page_config(
    page_title="Crack Sense | Structural Concrete Inspection AI",
    page_icon="🧱",
    layout="wide",
    initial_sidebar_state="auto",
)

NAV_SECTIONS = [
    "Dashboard",
    "Image Upload and Inspection",
    "Crack Segmentation",
    "Crack Measurements",
    "Crack Monitoring",
    "Preventive Maintenance",
    "NDT Testing",
    "Model Performance",
    "Inspection History",
    "Reports",
]
NAVIGATION_WIDGET_KEY = "navigation_widget"
PENDING_NAVIGATION_KEY = "_pending_navigation"
_LEGACY_NAVIGATION_KEY = "nav_section"


def _apply_pending_navigation() -> None:
    """Apply queued route changes before Streamlit instantiates the radio widget."""
    state = st.session_state

    # Remove the former widget key for sessions surviving a hot reload after the
    # navigation-state migration. It is no longer used as application state.
    state.pop(_LEGACY_NAVIGATION_KEY, None)
    pending = state.pop(PENDING_NAVIGATION_KEY, None)
    if pending in NAV_SECTIONS:
        state[NAVIGATION_WIDGET_KEY] = pending
    if state.get(NAVIGATION_WIDGET_KEY) not in NAV_SECTIONS:
        state[NAVIGATION_WIDGET_KEY] = "Dashboard"


def _navigate_to(section_name: str) -> None:
    if section_name not in NAV_SECTIONS:
        raise ValueError(f"Unknown navigation destination: {section_name}")
    # This key is not owned by a widget. The next run applies it before the
    # navigation radio is instantiated, avoiding post-instantiation mutation.
    st.session_state[PENDING_NAVIGATION_KEY] = section_name
    st.rerun()


def main() -> None:
    _apply_pending_navigation()

    with st.sidebar:
        st.markdown("## 🧱 CRACK SENSE")
        st.caption("Concrete Crack Segmentation, Quantification & Monitoring")

        theme_mode = st.radio(
            "Interface Theme",
            ["Dark", "Light"],
            horizontal=True,
            key="ui_theme_mode",
        )
        palette = apply_theme(theme_mode)

        st.markdown("---")
        selected_section = st.radio(
            "Navigation",
            NAV_SECTIONS,
            key=NAVIGATION_WIDGET_KEY,
        )

        st.markdown("---")
        st.markdown("**Primary Segmentation Model**")
        unet_status = get_unet_checkpoint_status()
        if unet_status["available"]:
            st.caption(f"🟢 {unet_status['model_role']}: {unet_status['model_version']} ({unet_status['size_mb']} MB)")
        else:
            st.caption("🟡 CrackUNet-v2-384 candidate checkpoint missing")

        st.markdown("**Benchmark Classifiers**")
        for row in get_checkpoint_inventory(include_metadata=False):
            if row["available_locally"]:
                st.caption(f"🟢 {row['model_name']} ({row['size_mb']} MB)")
            elif row["release_configured"]:
                st.caption(f"🔵 {row['model_name']} (Release ready)")
            else:
                st.caption(f"🟡 {row['model_name']} (No local weights)")

        active_meta = st.session_state.get("active_image_meta")
        if active_meta:
            st.markdown("---")
            st.markdown("**Active Image**")
            st.caption(f"File: {active_meta.get('filename')}")
            st.caption(f"Modality: {active_meta.get('modality')}")

    routes = {
        "Dashboard": render_dashboard,
        "Image Upload and Inspection": render_upload_and_inspection,
        "Crack Segmentation": render_crack_segmentation,
        "Crack Measurements": render_crack_measurements,
        "Crack Monitoring": render_crack_monitoring,
        "Preventive Maintenance": render_preventive_maintenance,
        "NDT Testing": render_ndt_testing,
        "Model Performance": render_model_performance,
        "Inspection History": render_inspection_history,
        "Reports": render_reports,
    }
    routes[selected_section](palette, _navigate_to)

    st.markdown(
        """
        <div class="cs-footer">
            CRACK SENSE | Concrete Crack Detection, Segmentation, Measurement &amp; Monitoring Framework<br/>
            Preliminary AI-assisted inspection support — results must be reviewed by qualified structural engineers.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
