"""Crack Measurements section: pixel metrics vs calibrated physical measurements."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import load_settings
from src.segmentation.measurements import calibrate_scale_from_reference, quantify_crack_mask


def render_crack_measurements(palette: dict[str, str], on_navigate) -> None:
    """Render pixel and optionally calibrated physical crack measurements."""
    st.markdown('<div class="cs-section-header">Crack Measurements &amp; Calibration</div>', unsafe_allow_html=True)
    st.caption(
        "Computes pixel crack area, skeleton-based length, average width (Area / Skeleton Length), max width, "
        "crack count, and crack density (skeleton length divided by image area, in px⁻¹). "
        "Physical units (mm / mm²) are reported ONLY with valid scale calibration."
    )

    seg = st.session_state.get("active_segmentation")
    image_hash = st.session_state.get("active_image_hash")
    if seg is None or st.session_state.get("active_segmentation_hash") != image_hash:
        st.info("Run **Crack Segmentation** on an active image first to compute crack measurements.")
        if st.button("Go to Crack Segmentation", type="primary"):
            on_navigate("Crack Segmentation")
        return

    st.markdown("#### Scale Calibration")
    cal_mode = st.radio(
        "Calibration Mode",
        ["Uncalibrated (Pixel Measurements Only)", "Known Reference Dimension (mm / px)", "Direct Scale (mm per pixel)"],
        horizontal=True,
        key="meas_cal_mode",
    )

    cal_info = None
    mm_per_px = None
    try:
        if cal_mode == "Known Reference Dimension (mm / px)":
            c1, c2 = st.columns(2)
            ref_mm = c1.number_input("Reference Length (mm)", min_value=0.0, value=0.0, step=5.0, key="cal_ref_mm_v2")
            ref_px = c2.number_input("Reference Span in Image (pixels)", min_value=0.0, value=0.0, step=10.0, key="cal_ref_px_v2")
            if ref_mm > 0 and ref_px > 0:
                cal_info = calibrate_scale_from_reference(reference_length_mm=ref_mm, reference_pixels=ref_px)
                mm_per_px = cal_info["mm_per_pixel"]
                st.success(f"Calibration active: `1 px = {mm_per_px:.6f} mm` ({cal_info['px_per_mm']:.3f} px/mm)")
            else:
                st.warning("Enter positive reference length and pixel span to enable physical measurements.")
        elif cal_mode == "Direct Scale (mm per pixel)":
            direct = st.number_input("Scale (mm / pixel)", min_value=0.0, value=0.0, step=0.05, format="%.4f", key="cal_direct_mm_px_v2")
            if direct > 0:
                cal_info = calibrate_scale_from_reference(mm_per_pixel=direct)
                mm_per_px = cal_info["mm_per_pixel"]
                st.success(f"Calibration active: `1 px = {mm_per_px:.6f} mm`")
            else:
                st.warning("Scale must be positive.")
    except ValueError as exc:
        st.error(str(exc))

    min_px = int(load_settings()["unet"].get("min_crack_pixels", 10))
    meas = quantify_crack_mask(
        seg["binary_mask"],
        mm_per_pixel=mm_per_px,
        min_component_pixels=min_px,
        calibration_info=cal_info,
    )
    st.session_state["active_measurements"] = meas

    st.markdown("#### Pixel-Space Measurements (Always Available)")
    st.markdown(
        """
        <style>
        .cs-measurement-grid [data-testid="stMetric"] {
            min-width: 0;
            height: 100%;
            padding: clamp(0.55rem, 1.4vw, 0.9rem);
        }
        .cs-measurement-grid [data-testid="stMetricLabel"] {
            white-space: normal !important;
            overflow-wrap: anywhere;
            font-size: clamp(0.72rem, 1vw, 0.9rem);
        }
        .cs-measurement-grid [data-testid="stMetricValue"] {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere;
            word-break: break-word;
            font-size: clamp(0.82rem, 1.35vw, 1.35rem) !important;
            line-height: 1.25;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="cs-measurement-grid">', unsafe_allow_html=True)
    metric_rows = (
        (
            ("Crack Area", f"{int(meas['crack_pixel_area']):,} px²", "Number of positive crack-mask pixels."),
            ("Area Ratio", f"{meas['crack_area_ratio_percent']:.3f}%", "Crack pixels divided by total image pixels, as a percentage."),
            ("Crack Length", f"{meas['crack_length_px']:,.1f} px", "Estimated arc length of the crack skeleton."),
        ),
        (
            ("Average Width", f"{meas['avg_crack_width_px']:,.2f} px", "Crack area divided by estimated skeleton length."),
            ("Maximum Width", f"{meas['max_crack_width_px']:,.2f} px", "Maximum distance-transform width along the skeleton."),
            ("Crack Count", f"{meas['crack_count']:,}", "Number of connected crack components."),
        ),
    )
    for row in metric_rows:
        cards = st.columns([1, 1, 1])
        for card, (label, value, help_text) in zip(cards, row):
            card.metric(label, value, help=help_text)
    st.markdown('</div>', unsafe_allow_html=True)

    st.caption(
        "Estimated pixel crack density = skeleton length / total image pixels "
        f"= `{meas['crack_density_px_per_px2']:.6f} px⁻¹`."
    )
    st.caption(
        "**Value provenance:** area and crack count are *measured* from the mask; length and widths are "
        "*estimated* from the skeleton / distance transform; physical units are *calibrated* only with a valid "
        "scale; crack depth is *unavailable* from surface photographs."
    )

    st.markdown("#### Calibrated Physical Measurements")
    if meas["calibrated"]:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Crack Area", f"{meas['crack_area_mm2']:.2f} mm²")
        m2.metric("Crack Length", f"{meas['crack_length_mm']:.2f} mm")
        m3.metric("Avg Width", f"{meas['avg_crack_width_mm']:.3f} mm")
        m4.metric("Max Width", f"{meas['max_crack_width_mm']:.3f} mm")
        m5.metric("Crack Density", f"{meas['crack_density_m_per_m2']:.4f} m/m²")
    else:
        st.info("Physical units (mm, cm, mm², m/m²) are withheld because no valid scale calibration is active.")

    st.warning(f"**Crack Depth:** {meas['crack_depth_note']}")

    if meas["components"]:
        st.markdown("#### Separated Crack Components")
        comp_rows = []
        for comp in meas["components"]:
            row = {
                "Crack ID": comp["crack_id"],
                "Area (px)": comp["area_px"],
                "Skeleton Length (px)": comp["length_px"],
                "Avg Width (px)": comp["avg_width_px"],
                "Max Width (px)": comp["max_width_px"],
                "Centroid (x, y)": f"({comp['centroid_px'][0]}, {comp['centroid_px'][1]})",
            }
            if meas["calibrated"] and mm_per_px:
                row["Length (mm)"] = round(comp["length_px"] * mm_per_px, 2)
                row["Avg Width (mm)"] = round(comp["avg_width_px"] * mm_per_px, 3)
            comp_rows.append(row)
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
