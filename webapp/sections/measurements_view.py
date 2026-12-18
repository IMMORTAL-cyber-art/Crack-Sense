"""Crack Measurements section - Scale calibration and measurement results."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import load_settings
from src.segmentation.measurements import calibrate_scale_from_reference, quantify_crack_mask
from webapp.sections.upload_inspection import render_thermal_validation_status


def render_crack_measurements(palette: dict[str, str], on_navigate) -> None:
    """Render pixel and optionally calibrated physical crack measurements."""
    # Page header
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Calibrate scale and compute pixel-space and physical crack metrics from segmentation masks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    seg = st.session_state.get("active_segmentation")
    image_hash = st.session_state.get("active_image_hash")
    if seg is None or st.session_state.get("active_segmentation_hash") != image_hash:
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">📏</div>
                <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">No segmentation results</div>
                <div style="font-size: 0.875rem; color: {palette['text_secondary']}; margin-bottom: 1.5rem;">Run Crack Segmentation first to compute measurements.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to Crack Segmentation", type="primary"):
            on_navigate("Crack Segmentation")
        return

    # Thermal gate: RGB U-Net measurements must not be presented for thermal images.
    active_meta = st.session_state.get("active_image_meta") or {}
    if active_meta.get("modality") == "Thermal Inspection" and not str(seg.get("model_version", "")).startswith("Imported External Mask"):
        st.warning(
            "Thermal Inspection image: RGB U-Net measurements are not shown. The RGB-trained model is not "
            "validated for thermal crack detection; see Thermal Validation Status below."
        )
        render_thermal_validation_status(palette)
        return

    # Scale Calibration
    st.markdown('<div class="cs-section-header">Scale Calibration</div>', unsafe_allow_html=True)
    st.caption("Physical units (mm, mm²) are reported ONLY with valid scale calibration. Without calibration, only pixel measurements are available.")

    cal_mode = st.radio(
        "Calibration Mode",
        ["Uncalibrated (Pixel Measurements Only)", "Known Reference Dimension (mm / px)", "Direct Scale (mm per pixel)"],
        horizontal=True,
        key="meas_cal_mode",
        label_visibility="collapsed",
    )

    cal_info = None
    mm_per_px = None

    try:
        if cal_mode == "Known Reference Dimension (mm / px)":
            col1, col2 = st.columns(2)
            with col1:
                ref_mm = st.number_input("Reference Length (mm)", min_value=0.0, value=0.0, step=5.0, key="cal_ref_mm_v2")
            with col2:
                ref_px = st.number_input("Reference Span in Image (pixels)", min_value=0.0, value=0.0, step=10.0, key="cal_ref_px_v2")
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

    # Compute measurements
    min_px = int(load_settings()["unet"].get("min_crack_pixels", 10))
    meas = quantify_crack_mask(
        seg["binary_mask"],
        mm_per_pixel=mm_per_px,
        min_component_pixels=min_px,
        calibration_info=cal_info,
    )
    st.session_state["active_measurements"] = meas

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Pixel-Space Measurements
    st.markdown('<div class="cs-section-header">Pixel-Space Measurements</div>', unsafe_allow_html=True)
    st.caption("Always available regardless of calibration. Length and widths are estimated from skeleton/distance transform.")

    metric_rows = (
        (
            ("Crack Area", f"{int(meas['crack_pixel_area']):,} px²", "Positive crack-mask pixels"),
            ("Area Ratio", f"{meas['crack_area_ratio_percent']:.3f}%", "Crack pixels / total pixels × 100"),
            ("Crack Length", f"{meas['crack_length_px']:,.1f} px", "Skeleton arc length (8-connected)"),
        ),
        (
            ("Average Width", f"{meas['avg_crack_width_px']:,.2f} px", "Area / skeleton length"),
            ("Maximum Width", f"{meas['max_crack_width_px']:,.2f} px", "Max distance-transform width"),
            ("Crack Count", f"{meas['crack_count']:,}", f"8-connected components (≥{min_px} px)"),
        ),
    )

    for row in metric_rows:
        cols = st.columns(3)
        for col, (label, value, help_text) in zip(cols, row):
            with col:
                st.markdown(
                    f"""
                    <div class="cs-metric-card">
                        <div class="cs-metric-label">{label}</div>
                        <div class="cs-metric-value">{value}</div>
                        <div style="font-size: 0.7rem; color: {palette['muted']}; margin-top: 0.5rem;">{help_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Density and provenance
    st.markdown(
        f"""
        <div style="display: flex; gap: 2rem; margin-top: 1rem; font-size: 0.8rem; color: {palette['text_secondary']}; flex-wrap: wrap;">
            <div>Crack density: <code>{meas['crack_density_px_per_px2']:.6f} px⁻¹</code></div>
            <div>Area & count: <strong>measured</strong> from mask</div>
            <div>Length & widths: <strong>estimated</strong> from skeleton/distance transform</div>
            <div>Physical units: <strong>{'calibrated' if meas['calibrated'] else 'unavailable'}</strong></div>
            <div>Crack depth: <strong>unavailable</strong> from surface photos</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Calibrated Physical Measurements
    st.markdown('<div class="cs-section-header">Calibrated Physical Measurements</div>', unsafe_allow_html=True)

    if meas["calibrated"]:
        m1, m2, m3, m4, m5 = st.columns(5)
        metrics_phys = [
            ("Crack Area", f"{meas['crack_area_mm2']:.2f} mm²"),
            ("Crack Length", f"{meas['crack_length_mm']:.2f} mm"),
            ("Avg Width", f"{meas['avg_crack_width_mm']:.3f} mm"),
            ("Max Width", f"{meas['max_crack_width_mm']:.3f} mm"),
            ("Crack Density", f"{meas['crack_density_m_per_m2']:.4f} m/m²"),
        ]
        for col, (label, value) in zip([m1, m2, m3, m4, m5], metrics_phys):
            with col:
                st.markdown(
                    f"""
                    <div class="cs-metric-card" style="border-color: {palette['success_border']}; background: {palette['success_bg']};">
                        <div class="cs-metric-label">{label}</div>
                        <div class="cs-metric-value" style="color: {palette['success']};">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 2rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🔒</div>
                <div style="font-weight: 500; margin-bottom: 0.5rem;">Physical units withheld</div>
                <div style="font-size: 0.875rem; color: {palette['text_secondary']};">Enable scale calibration above to view mm/mm² measurements.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Depth note
    st.warning(f"**Crack Depth:** {meas['crack_depth_note']}")

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Component Details
    if meas["components"]:
        st.markdown('<div class="cs-section-header">Separated Crack Components</div>', unsafe_allow_html=True)
        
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