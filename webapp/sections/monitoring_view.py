"""Crack Monitoring section - Structure registry, inspection recording, and progression comparison."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.monitoring import compare_inspections
from webapp.utils import get_monitoring_store


def render_crack_monitoring(palette: dict[str, str], on_navigate) -> None:
    """Render crack monitoring over time workflow."""
    # Page header
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Register structures, record timestamped inspections, align photographs, and track crack progression.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    store = get_monitoring_store()

    # Tab-like sections using expanders
    tab1, tab2, tab3 = st.tabs(["📋 Structures", "📸 Record Inspection", "📈 Compare & Progress"])

    with tab1:
        st.markdown('<div class="cs-subsection-header">Register Concrete Structure</div>', unsafe_allow_html=True)
        
        with st.form("register_structure_form", border=False):
            c1, c2 = st.columns(2)
            sid = c1.text_input("Structure ID", placeholder="e.g., BRIDGE-DECK-01")
            sname = c2.text_input("Structure Name", placeholder="e.g., North Bridge Deck Span 2")
            loc = c1.text_input("Inspection Location", placeholder="e.g., Pier 2 Downstream Face")
            stype = c2.text_input("Structure Type", value="Concrete Surface")
            snotes = st.text_area("Notes", height=80, placeholder="Additional context...")
            
            if st.form_submit_button("Save Structure", type="primary", use_container_width=True):
                if not sid.strip() or not loc.strip():
                    st.error("Structure ID and Inspection Location are required.")
                else:
                    rec = store.register_structure(sid, sname, loc, stype, snotes)
                    st.success(f"Registered structure `{rec['structure_id']}`.")
                    st.rerun()

        st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)
        
        # List structures
        structures = store.list_structures()
        st.markdown('<div class="cs-subsection-header">Registered Structures</div>', unsafe_allow_html=True)
        
        if structures:
            df = pd.DataFrame([
                {
                    "Structure ID": s["structure_id"],
                    "Name": s["name"],
                    "Location": s["inspection_location"],
                    "Type": s["structure_type"],
                    "Inspections": len(store.list_inspections(structure_id=s["structure_id"])),
                }
                for s in structures
            ])
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info("No structures registered yet. Add your first structure above.")

    with tab2:
        st.markdown('<div class="cs-subsection-header">Record Current Inspection</div>', unsafe_allow_html=True)
        
        active_img = st.session_state.get("active_image")
        active_seg = st.session_state.get("active_segmentation")
        active_meas = st.session_state.get("active_measurements")
        active_meta = st.session_state.get("active_image_meta") or {}
        
        structures = store.list_structures()
        structure_ids = [s["structure_id"] for s in structures]

        if active_img is None or active_meas is None:
            st.markdown(
                f"""
                <div class="cs-card" style="text-align: center; padding: 2rem;">
                    <div style="font-size: 2rem; margin-bottom: 0.75rem;">📷</div>
                    <div style="font-weight: 500; margin-bottom: 0.5rem;">No active inspection data</div>
                    <div style="font-size: 0.875rem; color: {palette['text_secondary']}; margin-bottom: 1.5rem;">
                        Load an image and run <strong>Crack Segmentation</strong> / <strong>Crack Measurements</strong> first.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # Show preview of what will be saved
            col_prev, col_form = st.columns([1, 1.5])
            
            with col_prev:
                st.markdown("**Inspection Preview**")
                st.image(active_img, width="stretch")
                st.caption(f"{active_meta.get('filename', 'Unknown')} — {active_meta.get('modality', 'Unknown')}")
                
                if active_seg:
                    st.image(active_seg["overlay_image"], caption="Segmentation overlay", width="stretch")
            
            with col_form:
                with st.form("save_inspection_form", border=False):
                    c1, c2, c3 = st.columns(3)
                    target_sid = c1.selectbox(
                        "Structure ID",
                        structure_ids if structure_ids else ["STRUCT-001"],
                        index=0,
                    )
                    insp_loc = c2.text_input(
                        "Inspection Location",
                        value=next((s["inspection_location"] for s in structures if s["structure_id"] == target_sid), "Zone A"),
                    )
                    insp_dt = c3.text_input(
                        "Date & Time (ISO)",
                        value=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                    )
                    insp_notes = st.text_area("Inspection Notes", placeholder="Weather, moisture, reference scale notes...", height=80)
                    
                    if st.form_submit_button("Save Inspection", type="primary", use_container_width=True):
                        saved = store.add_inspection(
                            structure_id=target_sid,
                            inspection_location=insp_loc,
                            inspection_date=insp_dt,
                            original_image=active_img,
                            binary_mask=active_seg["binary_mask"] if active_seg else None,
                            measurements=active_meas,
                            model_version=active_seg["model_version"] if active_seg else "Manual/Unsegmented",
                            modality=active_meta.get("modality", "Smartphone Photograph"),
                            lighting_condition=active_meta.get("lighting_condition", "Normal Daylight"),
                            inspection_notes=insp_notes,
                            segmentation_result=active_seg,
                            extra_metadata={
                                "original_filename": active_meta.get("filename"),
                                "original_format": active_meta.get("format"),
                                "original_width": active_meta.get("original_width"),
                                "original_height": active_meta.get("original_height"),
                            },
                        )
                        st.success(f"Saved inspection `{saved['inspection_id']}` for `{saved['structure_id']}`.")
                        st.rerun()

    with tab3:
        st.markdown('<div class="cs-subsection-header">Progression Analysis</div>', unsafe_allow_html=True)
        
        structures = store.list_structures()
        structure_ids = [s["structure_id"] for s in structures]

        if not structure_ids:
            st.info("No structures registered yet.")
            return

        sel_sid = st.selectbox("Select Structure", structure_ids, key="mon_selected_sid")
        records = store.list_inspections(structure_id=sel_sid)
        
        if not records:
            st.info(f"No inspections recorded for `{sel_sid}`.")
            return

        # History table
        df_hist = pd.DataFrame([
            {
                "Inspection ID": r["inspection_id"],
                "Date": r["inspection_date"],
                "Location": r["inspection_location"],
                "Model": r["model_version"],
                "Area (px)": r["crack_pixel_area"],
                "Length (px)": r["crack_length_px"],
                "Avg Width (px)": r["avg_crack_width_px"],
                "Max Width (px)": r["max_crack_width_px"],
                "Calibrated": r["calibrated"],
                "Area (mm²)": r.get("crack_area_mm2"),
                "Length (mm)": r.get("crack_length_mm"),
            }
            for r in records
        ])
        st.dataframe(df_hist, width="stretch", hide_index=True)

        # Progression charts
        if len(records) >= 2:
            st.markdown('<div class="cs-subsection-header">Metric Trends</div>', unsafe_allow_html=True)
            chart_df = df_hist[["Date", "Area (px)", "Length (px)", "Avg Width (px)"]].set_index("Date")
            st.line_chart(chart_df)

            # Comparison
            st.markdown('<div class="cs-subsection-header">Detailed Comparison</div>', unsafe_allow_html=True)
            
            c1, c2 = st.columns(2)
            prev_idx = c1.selectbox(
                "Baseline Inspection",
                range(len(records)),
                index=0,
                format_func=lambda i: f"{records[i]['inspection_date']} ({records[i]['inspection_id']})",
                key="mon_prev_idx",
            )
            curr_idx = c2.selectbox(
                "Current Inspection",
                range(len(records)),
                index=len(records) - 1,
                format_func=lambda i: f"{records[i]['inspection_date']} ({records[i]['inspection_id']})",
                key="mon_curr_idx",
            )

            manual_confirm = st.checkbox(
                "Manually confirm same surface location (override auto-alignment)",
                value=False,
                key="mon_manual_confirm",
            )

            if st.button("Align & Compare", type="primary", use_container_width=True, key="mon_compare_btn"):
                prev_rec, curr_rec = records[prev_idx], records[curr_idx]
                prev_img, prev_mask = store.load_inspection_assets(prev_rec)
                curr_img, curr_mask = store.load_inspection_assets(curr_rec)
                comp = compare_inspections(
                    prev_rec,
                    curr_rec,
                    previous_image=prev_img,
                    current_image=curr_img,
                    previous_mask=prev_mask,
                    current_mask=curr_mask,
                    manual_confirmed=manual_confirm,
                )
                st.session_state["active_monitoring_comparison"] = comp

            comp = st.session_state.get("active_monitoring_comparison")
            if comp:
                align = comp["alignment"]
                if comp["comparison_blocked_pending_confirmation"]:
                    st.error(f"Comparison blocked: {align['reason']}")
                else:
                    if align.get("alignment_reliable"):
                        st.success(f"Alignment verified: {align['reason']}")
                    else:
                        st.warning(f"Proceeding under manual confirmation: {align['reason']}")

                    dpx = comp["deltas_px"]
                    d1, d2, d3, d4 = st.columns(4)
                    d1.metric("Area Change", f"{dpx['area_change_px']:+.1f} px", f"{dpx['area_change_percent'] or 0:+.1f}%")
                    d2.metric("Length Change", f"{dpx['length_change_px']:+.1f} px", f"{dpx['length_change_percent'] or 0:+.1f}%")
                    d3.metric("Avg Width Change", f"{dpx['avg_width_change_px']:+.2f} px")
                    d4.metric("Max Width Change", f"{dpx['max_width_change_px']:+.2f} px")

                    if comp.get("deltas_mm"):
                        dmm = comp["deltas_mm"]
                        st.write(
                            f"**Calibrated Deltas:** Area `{dmm['area_change_mm2']:+.2f} mm²` | "
                            f"Length `{dmm['length_change_mm']:+.2f} mm` | "
                            f"Avg Width `{dmm['avg_width_change_mm']:+.3f} mm`"
                        )
                        if comp.get("deltas_mm_basis"):
                            st.caption(comp["deltas_mm_basis"])
                    else:
                        st.caption("Calibrated deltas unavailable: both inspections need valid scale calibration and reliable alignment.")

                    matched = comp["component_matching"]["matched_cracks"]
                    if matched:
                        st.markdown("**Matched Individual Cracks**")
                        st.dataframe(pd.DataFrame(matched), width="stretch", hide_index=True)
        else:
            st.info("Record at least 2 inspections to compare progression.")