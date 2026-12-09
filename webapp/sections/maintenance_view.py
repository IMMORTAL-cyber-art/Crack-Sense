"""Preventive Maintenance section: preliminary AI-assisted condition assessment & maintenance log."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import load_settings
from src.maintenance import assess_preventive_maintenance
from webapp.utils import get_monitoring_store


def render_preventive_maintenance(palette: dict[str, str], on_navigate) -> None:
    """Render preliminary preventive maintenance assessment and maintenance log."""
    st.markdown('<div class="cs-section-header">Preventive Maintenance Assessment</div>', unsafe_allow_html=True)
    st.warning(
        "Preliminary AI-assisted assessment only — does NOT certify structural safety. "
        "All findings must be reviewed by a qualified structural engineer."
    )

    store = get_monitoring_store()
    structures = store.list_structures()
    structure_ids = [s["structure_id"] for s in structures]

    meas = st.session_state.get("active_measurements")
    comp = st.session_state.get("active_monitoring_comparison")
    selected_sid = st.selectbox(
        "Structure Context (Optional)",
        ["Active Session Only"] + structure_ids,
        key="maint_structure_sel",
    )

    history = store.list_inspections(selected_sid) if selected_sid != "Active Session Only" else []
    maint_log = store.list_maintenance_log(selected_sid if selected_sid != "Active Session Only" else None)

    if meas is None and history:
        latest = history[-1]
        meas = latest
        st.info(f"Using latest stored inspection `{latest['inspection_id']}` for `{selected_sid}`.")

    if meas is None:
        st.info("Run **Crack Segmentation** / **Crack Measurements** (or select a structure with stored inspections) to generate an assessment.")
    else:
        assessment = assess_preventive_maintenance(
            measurements=meas,
            inspection_history=history,
            comparison=comp,
            maintenance_history=maint_log,
        )
        st.session_state["active_maintenance_assessment"] = assessment

        c1, c2, c3 = st.columns(3)
        c1.metric("Preliminary Condition", assessment["current_condition"])
        c2.metric("Suggested Interval", f"{assessment['suggested_inspection_interval_days']} days")
        c3.metric("Next Suggested Check", assessment["suggested_next_inspection_date"])

        st.markdown("#### Observed Changes")
        for item in assessment["observed_changes"]:
            st.write(f"- {item}")

        st.markdown("#### Potential Risk Indicators")
        for risk in assessment["risk_indicators"]:
            st.write(f"- {risk}")

        st.markdown("#### Recommended Follow-Up Actions")
        for act in assessment["recommended_follow_up_actions"]:
            st.write(f"- {act}")

        with st.expander("Transparent Configurable Thresholds (config/settings.json)", expanded=False):
            st.json(assessment["thresholds_used"])

    st.markdown("---")
    st.markdown("### Maintenance History Log")
    with st.form("log_maintenance_form"):
        c1, c2, c3 = st.columns(3)
        log_sid = c1.text_input("Structure ID", value=structure_ids[0] if structure_ids else "STRUCT-001")
        log_date = c2.text_input("Date", value=datetime.now().strftime("%Y-%m-%d"))
        log_by = c3.text_input("Performed / Verified By", placeholder="Engineer / Inspector Name")
        action_taken = st.text_input("Maintenance / Inspection Action Taken", placeholder="e.g., Epoxy crack sealing / physical width gauge check")
        log_notes = st.text_area("Notes", height=60)
        if st.form_submit_button("Add Maintenance Entry"):
            if not log_sid.strip() or not action_taken.strip():
                st.error("Structure ID and Action Taken are required.")
            else:
                entry = store.add_maintenance_entry(log_sid, action_taken, log_by or "Unspecified", log_date, log_notes)
                st.success(f"Recorded maintenance entry `{entry['entry_id']}`.")
                maint_log = store.list_maintenance_log(selected_sid if selected_sid != "Active Session Only" else None)

    if maint_log:
        st.dataframe(pd.DataFrame(maint_log), width="stretch", hide_index=True)
    else:
        st.info("No maintenance history entries recorded yet.")
