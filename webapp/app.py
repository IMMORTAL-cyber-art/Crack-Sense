"""
Crack Sense — Main Streamlit Entry Point.
Complete structural layout: fixed sidebar, top header, content container, custom navigation.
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
from webapp.styles import (
    apply_theme,
    render_sidebar,
    render_header,
)
from webapp.utils import get_checkpoint_inventory


st.set_page_config(
    page_title="Crack Sense | Structural Concrete Inspection AI",
    page_icon="🧱",
    layout="wide",
    initial_sidebar_state="expanded",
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

    state.pop(_LEGACY_NAVIGATION_KEY, None)
    pending = state.pop(PENDING_NAVIGATION_KEY, None)
    if pending in NAV_SECTIONS:
        state[NAVIGATION_WIDGET_KEY] = pending
    if state.get(NAVIGATION_WIDGET_KEY) not in NAV_SECTIONS:
        state[NAVIGATION_WIDGET_KEY] = "Dashboard"


def _navigate_to(section_name: str) -> None:
    if section_name not in NAV_SECTIONS:
        raise ValueError(f"Unknown navigation destination: {section_name}")
    st.session_state[PENDING_NAVIGATION_KEY] = section_name
    st.rerun()


def main() -> None:
    _apply_pending_navigation()

    # Apply theme and get palette
    theme_mode = st.session_state.get("ui_theme_mode", "Dark")
    palette = apply_theme(theme_mode)

    selected_section = st.session_state.get(NAVIGATION_WIDGET_KEY, "Dashboard")

    # Get data for sidebar
    unet_status = get_unet_checkpoint_status()
    checkpoint_inventory = get_checkpoint_inventory(include_metadata=False)
    active_image_meta = st.session_state.get("active_image_meta")

    # Render sidebar (brand, custom navigation buttons, model status, theme radio)
    render_sidebar(palette, NAV_SECTIONS, selected_section, unet_status, checkpoint_inventory, active_image_meta, _navigate_to)

    # Render top header
    render_header(palette, selected_section, theme_mode)

    # Route to section (main-block container offset is handled in styles.py CSS)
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

    # Footer
    st.markdown(
        f"""
        <div class="cs-divider"></div>
        <div style="color: {palette['muted']}; font-size: 0.75rem; text-align: center; padding: 1.5rem 0;">
            CRACK SENSE | Concrete Crack Detection, Segmentation, Measurement &amp; Monitoring Framework<br/>
            Preliminary AI-assisted inspection support — results must be reviewed by qualified structural engineers.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()