"""NDT Testing section: modular GPR, Ultrasonic, Acoustic Emission/Displacement, and Fibre Optic workflows."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ndt import (
    analyze_ae_displacement,
    analyze_fibre_optic,
    analyze_gpr_inspection,
    analyze_ultrasonic_inspection,
    generate_ae_demo_data,
    generate_fibre_optic_demo_data,
    generate_gpr_demo_data,
    generate_ultrasonic_demo_data,
)


def _append_ndt_record(record: dict) -> None:
    records = st.session_state.get("ndt_records", [])
    records.append(record)
    st.session_state["ndt_records"] = records


def render_ndt_testing(palette: dict[str, str], on_navigate) -> None:
    """Render Non-Destructive Testing (NDT) integration tabs."""
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Separate sensor and subsurface testing modules — GPR, ultrasonic, acoustic emission/displacement, and fibre optic. Ordinary RGB photos and U-Net do NOT replace physical NDT. Demo generators are strictly labeled for interface testing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_gpr, tab_us, tab_ae, tab_fo = st.tabs([
        "A. Ground Penetrating Radar (GPR)",
        "B. Ultrasonic Testing (UPV)",
        "C. Acoustic Emission & Displacement",
        "D. Fibre Optic Sensors (DFOS)",
    ])

    # ==================== GPR TAB ====================
    with tab_gpr:
        st.markdown("#### Ground Penetrating Radar (GPR)")

        with st.expander("GPR Input Guide", expanded=False):
            st.markdown(
                "**Processed Radargram Image (Required):** Upload a processed GPR B-scan image (PNG, JPG, TIFF, etc.). "
                "This is the primary visual input.\n\n"
                "**GPR Trace CSV (Optional Advanced Input):** Upload a CSV file containing trace/profile data. "
                "Expected columns: `position_m` (distance along scan), `twtt_ns` (two-way travel time), "
                "`reflection_amplitude` or `amplitude` (signal strength). Additional numeric columns are accepted. "
                "This enables quantitative trace analysis and depth picking.\n\n"
                "**Dielectric Calibration & TWTT:** Depth estimation is ONLY computed when ALL three conditions are met:\n"
                "1. **Dielectric Constant (εᵣ) > 0** — concrete dielectric constant (typical 6–12)\n"
                "2. **Picked Reflection TWTT > 0** — two-way travel time in nanoseconds from radargram\n"
                "3. **Ground Truth Verified** — checkbox confirming calibration was validated against cores/trenches\n\n"
                "**Formula:** `Depth (m) = (c × TWTT) / (2 × √εᵣ)` where c = 0.2998 m/ns\n\n"
                "**Specialist Interpretation:** Free-text field for engineer's assessment. "
                "GPR does NOT directly identify every concrete defect type — it detects dielectric contrasts "
                "(rebars, voids, moisture, delaminations). Crack identification requires correlation with surface inspection."
            )

        if st.button("Load Clearly Labeled GPR Demo Data (Interface Test)", key="gpr_demo_btn"):
            st.session_state["gpr_demo_payload"] = generate_gpr_demo_data()
        demo = st.session_state.get("gpr_demo_payload")
        if demo:
            st.warning(demo["label"])

        c1, c2, c3 = st.columns(3)
        gpr_loc = c1.text_input("Scan Location", value="Zone A — Slab", key="gpr_loc")
        gpr_len = c2.number_input("Scan Length (m)", min_value=0.0, value=float(demo["scan_length_m"]) if demo else 2.0, key="gpr_len")
        gpr_h = c3.number_input("Scan Height / Window (m)", min_value=0.0, value=float(demo["scan_height_m"]) if demo else 0.5, key="gpr_h")

        c4, c5, c6 = st.columns(3)
        use_cal = c4.checkbox("Dielectric Calibration & Ground Truth Verified", value=bool(demo["ground_truth_verified"]) if demo else False, key="gpr_cal",
                              help="Check only if dielectric constant and TWTT pick were validated against physical cores/trenches.")
        er = c5.number_input("Dielectric Constant (εᵣ)", min_value=0.0, value=float(demo["dielectric_constant"]) if demo else 9.0, step=0.1, key="gpr_er",
                              help="Concrete relative permittivity. Typical range: 6–12. Required for depth estimation.")
        twtt = c6.number_input("Picked Reflection TWTT (ns)", min_value=0.0, value=float(demo["picked_twtt_ns"]) if demo else 0.0, step=0.1, key="gpr_twtt",
                                help="Two-way travel time of picked reflection in nanoseconds. Required for depth estimation.")

        st.markdown("##### Inputs")
        gpr_img = st.file_uploader("Upload Processed GPR Radargram Image (Required)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"], key="gpr_img_up")
        gpr_csv = st.file_uploader("Upload GPR Trace CSV (Optional)", type=["csv"], key="gpr_csv_up",
                                    help="CSV with columns: position_m, twtt_ns, reflection_amplitude (or amplitude). Enables quantitative trace analysis.")
        gpr_interp = st.text_area("Specialist Defect Interpretation", value="Pending Specialist Interpretation", key="gpr_interp",
                                   help="Engineer's assessment. GPR detects dielectric contrasts (rebars, voids, moisture, delaminations) — not directly all crack types.")

        if st.button("Process GPR Inspection", type="primary", key="gpr_run_btn"):
            # Validation
            if gpr_img is None and not demo:
                st.error("Please upload a processed GPR radargram image or load demo data.")
            else:
                try:
                    res = analyze_gpr_inspection(
                        scan_location=gpr_loc,
                        scan_length_m=gpr_len,
                        scan_height_m=gpr_h,
                        radargram_source=gpr_img.getvalue() if gpr_img else (demo["radargram_bytes"] if demo else None),
                        radargram_filename=gpr_img.name if gpr_img else ("demo_gpr.png" if demo else None),
                        csv_data=gpr_csv.getvalue() if gpr_csv else (demo["csv_bytes"] if demo else None),
                        dielectric_constant=er if er > 0 else None,
                        picked_twtt_ns=twtt if twtt > 0 else None,
                        ground_truth_verified=use_cal,
                        interpreter_assessment=gpr_interp,
                        is_demo_data=bool(demo and not gpr_img and not gpr_csv),
                    )
                    _append_ndt_record(res["record"])

                    # Results display
                    st.markdown("##### Results")
                    if res["radargram_image"] is not None:
                        st.image(res["radargram_image"], caption="GPR Radargram", width="stretch")
                    if res["trace_df"] is not None:
                        num_cols = res["trace_df"].select_dtypes(include="number").columns.tolist()
                        if num_cols:
                            st.line_chart(res["trace_df"][num_cols[:2]])

                    # Depth result
                    record = res["record"]
                    if record.get("crack_depth") is not None:
                        st.success(f"Estimated Reflector Depth: **{record['crack_depth']:.4f} m** (calibrated)")
                        st.caption(f"Formula: d = (c × {record['calibration_details']['picked_twtt_ns']} ns) / (2 × √{record['calibration_details']['dielectric_constant_er']})")
                    else:
                        reason = record.get("calibration_details", {}).get("depth_unavailable_reason", "Depth requires calibrated dielectric constant, positive picked TWTT, and ground-truth verification.")
                        st.info(f"Depth estimation not available: {reason}")

                    with st.expander("Full Inspection Record (JSON)", expanded=False):
                        st.json(record)
                except Exception as exc:
                    st.error(f"GPR processing error: {exc}")

    # ==================== ULTRASONIC TAB ====================
    with tab_us:
        st.markdown("#### Ultrasonic Testing (UPV / Pulse Echo)")
        st.info("Arbitrary waveform plots are never automatically interpreted as confirmed cracks.")

        if st.button("Load Clearly Labeled Ultrasonic Demo Data (Interface Test)", key="us_demo_btn"):
            st.session_state["us_demo_payload"] = generate_ultrasonic_demo_data()
        demo = st.session_state.get("us_demo_payload")
        if demo:
            st.warning(demo["label"])

        c1, c2, c3 = st.columns(3)
        us_loc = c1.text_input("Scan Location", value="Pier 1 Face", key="us_loc")
        us_len = c2.number_input("Scan Length (m)", min_value=0.0, value=1.5, key="us_len")
        us_h = c3.number_input("Scan Height (m)", min_value=0.0, value=0.5, key="us_h")

        c4, c5, c6, c7 = st.columns(4)
        us_cal = c4.checkbox("UPV Calibrated", value=bool(demo["calibrated"]) if demo else False, key="us_cal")
        us_spacing = c5.number_input("Transducer Spacing L (mm)", min_value=0.0, value=float(demo["transducer_spacing_mm"]) if demo else 200.0, key="us_spacing")
        us_tsound = c6.number_input("Sound Transit Time (μs)", min_value=0.0, value=float(demo["sound_transit_time_us"]) if demo else 42.0, key="us_tsound")
        us_tcrack = c7.number_input("Across-Crack Time (μs)", min_value=0.0, value=float(demo["crack_transit_time_us"]) if demo else 0.0, key="us_tcrack")

        us_img = st.file_uploader("Upload Ultrasonic Scan Image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"], key="us_img_up")
        us_csv = st.file_uploader("Upload Ultrasonic Signal CSV", type=["csv"], key="us_csv_up")

        if st.button("Process Ultrasonic Inspection", type="primary", key="us_run_btn"):
            try:
                res = analyze_ultrasonic_inspection(
                    scan_location=us_loc,
                    scan_length_m=us_len,
                    scan_height_m=us_h,
                    scan_image_source=us_img.getvalue() if us_img else None,
                    scan_image_filename=us_img.name if us_img else None,
                    signal_csv=us_csv.getvalue() if us_csv else (demo["csv_bytes"] if demo else None),
                    transducer_spacing_mm=us_spacing if us_spacing > 0 else None,
                    sound_transit_time_us=us_tsound if us_tsound > 0 else None,
                    crack_transit_time_us=us_tcrack if us_tcrack > 0 else None,
                    calibrated=us_cal,
                    is_demo_data=bool(demo and not us_img and not us_csv),
                )
                _append_ndt_record(res["record"])
                if res["scan_image"] is not None:
                    st.image(res["scan_image"], caption="Ultrasonic Scan", width="stretch")
                if res["signal_df"] is not None:
                    num_cols = res["signal_df"].select_dtypes(include="number").columns.tolist()
                    if num_cols:
                        st.line_chart(res["signal_df"][num_cols[:3]])
                with st.expander("Full Inspection Record (JSON)", expanded=False):
                    st.json(res["record"])
            except Exception as exc:
                st.error(f"Ultrasonic processing error: {exc}")

    # ==================== AE & DISPLACEMENT TAB ====================
    with tab_ae:
        st.markdown("#### Acoustic Emission (AE) & Displacement Sensors")
        st.info("Acoustic emission monitors crack activity and movement; it does NOT directly measure crack depth.")

        if st.button("Load Clearly Labeled AE & Displacement Demo Data (Interface Test)", key="ae_demo_btn"):
            st.session_state["ae_demo_payload"] = generate_ae_demo_data()
        demo = st.session_state.get("ae_demo_payload")
        if demo:
            st.warning(demo["label"])

        c1, c2, c3 = st.columns(3)
        ae_loc = c1.text_input("Sensor Location", value="Joint Block 4", key="ae_loc")
        ae_len = c2.number_input("Monitored Length (m)", min_value=0.0, value=2.0, key="ae_len")
        ae_h = c3.number_input("Monitored Height (m)", min_value=0.0, value=1.0, key="ae_h")
        ae_csv = st.file_uploader("Upload AE / Displacement CSV", type=["csv"], key="ae_csv_up")

        if st.button("Process AE & Displacement Data", type="primary", key="ae_run_btn"):
            try:
                csv_payload = ae_csv.getvalue() if ae_csv else (demo["csv_bytes"] if demo else None)
                if csv_payload is None:
                    raise ValueError("Upload an AE/displacement CSV or load the demo test dataset.")
                res = analyze_ae_displacement(
                    sensor_location=ae_loc,
                    monitored_length_m=ae_len,
                    monitored_height_m=ae_h,
                    csv_data=csv_payload,
                    is_demo_data=bool(demo and not ae_csv),
                )
                _append_ndt_record(res["record"])
                df = res["timeseries_df"]
                plot_cols = [c for c in ("ae_hits", "displacement_mm") if c in df.columns]
                if plot_cols:
                    chart_df = df.set_index("timestamp")[plot_cols] if "timestamp" in df.columns else df[plot_cols]
                    st.line_chart(chart_df)
                with st.expander("Full Inspection Record (JSON)", expanded=False):
                    st.json(res["record"])
            except Exception as exc:
                st.error(f"AE processing error: {exc}")

    # ==================== FIBRE OPTIC TAB ====================
    with tab_fo:
        st.markdown("#### Distributed Fibre Optic Sensors (DFOS)")

        if st.button("Load Clearly Labeled Fibre Optic Demo Data (Interface Test)", key="fo_demo_btn"):
            st.session_state["fo_demo_payload"] = generate_fibre_optic_demo_data()
        demo = st.session_state.get("fo_demo_payload")
        if demo:
            st.warning(demo["label"])

        c1, c2, c3 = st.columns(3)
        fo_loc = c1.text_input("Fibre Sensor Location", value="Crest Gallery", key="fo_loc")
        fo_len = c2.number_input("Fibre Length (m)", min_value=0.0, value=10.0, key="fo_len")
        fo_h = c3.number_input("Monitored Height (m)", min_value=0.0, value=1.0, key="fo_h")

        c4, c5 = st.columns(2)
        fo_cal = c4.checkbox("Spatial Calibration Active", value=bool(demo["calibrated"]) if demo else False, key="fo_cal")
        fo_dx = c5.number_input("Spatial Step dx (m)", min_value=0.0, value=float(demo["spatial_step_m"]) if demo else 0.1, key="fo_dx")
        fo_csv = st.file_uploader("Upload Fibre Optic Strain CSV", type=["csv"], key="fo_csv_up")

        if st.button("Process Fibre Optic Data", type="primary", key="fo_run_btn"):
            try:
                csv_payload = fo_csv.getvalue() if fo_csv else (demo["csv_bytes"] if demo else None)
                if csv_payload is None:
                    raise ValueError("Upload a DFOS strain CSV or load the demo test dataset.")
                res = analyze_fibre_optic(
                    sensor_location=fo_loc,
                    fibre_length_m=fo_len,
                    monitored_height_m=fo_h,
                    csv_data=csv_payload,
                    spatial_step_m=fo_dx if fo_dx > 0 else None,
                    calibrated=fo_cal,
                    is_demo_data=bool(demo and not fo_csv),
                )
                _append_ndt_record(res["record"])
                df = res["strain_df"]
                if "timestamp" in df.columns:
                    piv = df.pivot_table(index="position_m", columns="timestamp", values="strain_microstrain")
                    st.line_chart(piv)
                else:
                    st.line_chart(df.set_index("position_m")["strain_microstrain"])
                with st.expander("Full Inspection Record (JSON)", expanded=False):
                    st.json(res["record"])
            except Exception as exc:
                st.error(f"Fibre optic processing error: {exc}")

    ndt_records = st.session_state.get("ndt_records", [])
    if ndt_records:
        st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="cs-section-header">Recorded NDT Inspection Summary</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(ndt_records), width="stretch", hide_index=True)