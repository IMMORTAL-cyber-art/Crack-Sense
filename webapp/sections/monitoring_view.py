"""Crack Monitoring section: structure registry, timestamped inspections, alignment, and progression."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.monitoring import compare_inspections
from webapp.utils import get_monitoring_store


def render_crack_monitoring(palette: dict[str, str], on_navigate) -> None:
    """Render crack monitoring over time workflow."""
    st.markdown('<div class="cs-section-header">Crack Monitoring Over Time</div>', unsafe_allow_html=True)
    st.caption(
        "Register concrete structures/locations, record timestamped inspections, align photographs, "
        "match cracks across visits, and track crack progression."
    )

    store = get_monitoring_store()

    with st.expander("1. Register Concrete Structure / Inspection Location", expanded=False):
        with st.form("register_structure_form"):
            c1, c2 = st.columns(2)
            sid = c1.text_input("Structure ID", placeholder="e.g., BRIDGE-DECK-01")
            sname = c2.text_input("Structure Name", placeholder="e.g., North Bridge Deck Span 2")
            loc = c1.text_input("Inspection Location", placeholder="e.g., Pier 2 Downstream Face")
            stype = c2.text_input("Structure Type", value="Concrete Surface")
            snotes = st.text_area("Structure Notes", height=70)
            if st.form_submit_button("Save Structure"):
                if not sid.strip() or not loc.strip():
                    st.error("Structure ID and Inspection Location are required.")
                else:
                    rec = store.register_structure(sid, sname, loc, stype, snotes)
                    st.success(f"Registered structure `{rec['structure_id']}`.")

    structures = store.list_structures()
    structure_ids = [s["structure_id"] for s in structures]

    st.markdown("### 2. Record Current Inspection")
    active_img = st.session_state.get("active_image")
    active_seg = st.session_state.get("active_segmentation")
    active_meas = st.session_state.get("active_measurements")
    active_meta = st.session_state.get("active_image_meta") or {}

    if active_img is None or active_meas is None:
        st.info(
            "To record a new inspection snapshot, first load an image and run **Crack Segmentation** / **Crack Measurements**."
        )
    else:
        with st.form("save_inspection_form"):
            c1, c2, c3 = st.columns(3)
            target_sid = c1.text_input(
                "Structure ID",
                value=structure_ids[0] if structure_ids else "STRUCT-001",
            )
            insp_loc = c2.text_input(
                "Inspection Location",
                value=next((s["inspection_location"] for s in structures if s["structure_id"] == target_sid), "Zone A"),
            )
            insp_dt = c3.text_input(
                "Inspection Date & Time (ISO)",
                value=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            )
            insp_notes = st.text_area("Inspection Notes", placeholder="Weather, visible moisture, reference scale notes...", height=70)
            if st.form_submit_button("Save Inspection to Monitoring Store", type="primary"):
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
                structures = store.list_structures()
                structure_ids = [s["structure_id"] for s in structures]

    st.markdown("### 3. Compare Inspections & View Progression")
    if not structure_ids:
        st.info("No structures or inspections stored yet.")
        return

    sel_sid = st.selectbox("Select Structure ID to Monitor", structure_ids, key="mon_selected_sid")
    records = store.list_inspections(structure_id=sel_sid)
    if not records:
        st.info(f"No inspections recorded yet for `{sel_sid}`.")
        return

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
            "Area (mm^2)": r.get("crack_area_mm2"),
            "Length (mm)": r.get("crack_length_mm"),
        }
        for r in records
    ])
    st.dataframe(df_hist, width="stretch", hide_index=True)

    if len(records) >= 2:
        st.markdown("#### Progression Charts")
        chart_df = df_hist[["Date", "Area (px)", "Length (px)", "Avg Width (px)"]].set_index("Date")
        st.line_chart(chart_df)

        c1, c2 = st.columns(2)
        prev_idx = c1.selectbox(
            "Baseline (Previous) Inspection",
            range(len(records)),
            index=0,
            format_func=lambda i: f"{records[i]['inspection_date']} ({records[i]['inspection_id']})",
            key="mon_prev_idx",
        )
        curr_idx = c2.selectbox(
            "Follow-up (Current) Inspection",
            range(len(records)),
            index=len(records) - 1,
            format_func=lambda i: f"{records[i]['inspection_date']} ({records[i]['inspection_id']})",
            key="mon_curr_idx",
        )
        manual_confirm = st.checkbox(
            "Manually confirm these two photographs depict the same surface location (override if auto-alignment fails)",
            value=False,
            key="mon_manual_confirm",
        )

        if st.button("Align & Compare Selected Inspections", type="primary", key="mon_compare_btn"):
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
                st.error(
                    f"Automatic comparison blocked: {align['reason']} "
                    "Check manual confirmation above only if you have verified both images show the same crack region."
                )
            else:
                if align.get("alignment_reliable"):
                    st.success(f"Alignment verified: {align['reason']}")
                else:
                    st.warning(f"Proceeding under manual confirmation: {align['reason']}")

                dpx = comp["deltas_px"]
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Area Change (px)", f"{dpx['area_change_px']:+.1f} px", f"{dpx['area_change_percent'] or 0:+.1f}%")
                d2.metric("Length Change (px)", f"{dpx['length_change_px']:+.1f} px", f"{dpx['length_change_percent'] or 0:+.1f}%")
                d3.metric("Avg Width Change (px)", f"{dpx['avg_width_change_px']:+.2f} px")
                d4.metric("Max Width Change (px)", f"{dpx['max_width_change_px']:+.2f} px")

                if comp.get("deltas_mm"):
                    dmm = comp["deltas_mm"]
                    st.write(
                        f"**Calibrated Deltas:** Area `{dmm['area_change_mm2']:+.2f} mm^2` | "
                        f"Length `{dmm['length_change_mm']:+.2f} mm` | "
                        f"Avg Width `{dmm['avg_width_change_mm']:+.3f} mm`"
                    )
                    if comp.get("deltas_mm_basis"):
                        st.caption(comp["deltas_mm_basis"])
                else:
                    st.caption(
                        "Calibrated (mm) deltas are unavailable: both inspections need a valid scale calibration "
                        "and a reliable alignment. Pixel-space deltas are still reported above."
                    )

                matched = comp["component_matching"]["matched_cracks"]
                if matched:
                    st.markdown("**Matched Individual Cracks**")
                    st.dataframe(pd.DataFrame(matched), width="stretch", hide_index=True)
    else:
        st.info("Record at least 2 inspections for this structure to compare progression.")
