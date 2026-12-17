"""Inspection History section: searchable monitoring inspections and NDT records."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from webapp.utils import get_monitoring_store


def render_inspection_history(palette: dict[str, str], on_navigate) -> None:
    """Render searchable inspection history across structures and NDT logs."""
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Browse saved surface inspections, stored images/masks, and session NDT records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    store = get_monitoring_store()
    structures = store.list_structures()
    sid_options = ["All Structures"] + [s["structure_id"] for s in structures]

    c1, c2 = st.columns([1.0, 1.5])
    sel_sid = c1.selectbox("Filter by Structure ID", sid_options, key="hist_sid_filter")
    loc_q = c2.text_input("Filter by Location", placeholder="Type location keyword...", key="hist_loc_filter")

    records = store.list_inspections(
        structure_id=None if sel_sid == "All Structures" else sel_sid,
        location_filter=loc_q or None,
    )

    if not records:
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">📚</div>
                <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">No saved inspections</div>
                <div style="font-size: 0.875rem; color: {palette['text_secondary']};">No saved surface inspection records match the current filter.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame([
            {
                "Inspection ID": r["inspection_id"],
                "Structure ID": r["structure_id"],
                "Date": r["inspection_date"],
                "Location": r["inspection_location"],
                "Modality": r["modality"],
                "Model": r["model_version"],
                "Crack Detected": r["crack_detected"],
                "Area (px)": r["crack_pixel_area"],
                "Length (px)": r["crack_length_px"],
                "Avg Width (px)": r["avg_crack_width_px"],
                "Calibrated": r["calibrated"],
            }
            for r in records
        ])
        st.dataframe(df, width="stretch", hide_index=True)

        sel_id = st.selectbox(
            "Inspect Stored Assets",
            [r["inspection_id"] for r in records],
            key="hist_detail_id",
        )
        chosen = next(r for r in records if r["inspection_id"] == sel_id)
        img, mask = store.load_inspection_assets(chosen)
        col_a, col_b = st.columns(2)
        if img is not None:
            col_a.image(img, caption=f"Stored Original — {sel_id}", width="stretch")
        if mask is not None:
            col_b.image((mask * 255), caption=f"Stored Mask — {sel_id}", width="stretch")
        with st.expander("Full Inspection Metadata JSON"):
            st.json(chosen)

    ndt_records = st.session_state.get("ndt_records", [])
    if ndt_records:
        st.markdown('<div class="cs-section-header">Session NDT Records</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(ndt_records), width="stretch", hide_index=True)