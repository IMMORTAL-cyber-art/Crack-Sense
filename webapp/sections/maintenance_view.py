"""Preventive Maintenance section - Condition assessment and maintenance log."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import load_settings
from src.maintenance import assess_preventive_maintenance
from webapp.utils import get_monitoring_store


def render_preventive_maintenance(palette: dict[str, str], on_navigate) -> None:
    """Render preliminary preventive maintenance assessment and maintenance log."""
    # Page header
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">AI-assisted condition assessment and maintenance logging. Not a substitute for engineering judgment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "**Disclaimer:** Preliminary AI-assisted assessment only — does NOT certify structural safety. "
        "All findings must be reviewed by a qualified structural engineer."
    )

    store = get_monitoring_store()
    structures = store.list_structures()
    structure_ids = [s["structure_id"] for s in structures]

    # Input selection
    meas = st.session_state.get("active_measurements")
    comp = st.session_state.get("active_monitoring_comparison")
    selected_sid = st.selectbox(
        "Structure Context",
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
        st.markdown(
            f"""
            <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">🛡️</div>
                <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">No measurement data available</div>
                <div style="font-size: 0.875rem; color: {palette['text_secondary']}; margin-bottom: 1.5rem;">
                    Run <strong>Crack Segmentation</strong> / <strong>Crack Measurements</strong> or select a structure with stored inspections.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # Run assessment
        assessment = assess_preventive_maintenance(
            measurements=meas,
            inspection_history=history,
            comparison=comp,
            maintenance_history=maint_log,
        )
        st.session_state["active_maintenance_assessment"] = assessment

        # Assessment Summary Cards
        c1, c2, c3 = st.columns(3)
        
        condition = assessment["current_condition"]
        condition_colors = {
            "No Crack Detected": (palette['success'], palette['success_bg'], palette['success_border']),
            "Low / Minor": (palette['info'], palette['info_bg'], palette['info_border']),
            "Moderate": (palette['warning'], palette['warning_bg'], palette['warning_border']),
            "High": (palette['danger'], palette['danger_bg'], palette['danger_border']),
            "Critical / Rapid Progression": (palette['danger'], palette['danger_bg'], palette['danger_border']),
        }
        cond_color, cond_bg, cond_border = condition_colors.get(condition, (palette['text'], palette['surface'], palette['border']))

        with c1:
            st.markdown(
                f"""
                <div class="cs-metric-card" style="border-color: {cond_border}; background: {cond_bg};">
                    <div class="cs-metric-label">Preliminary Condition</div>
                    <div class="cs-metric-value" style="color: {cond_color};">{condition}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                f"""
                <div class="cs-metric-card">
                    <div class="cs-metric-label">Suggested Interval</div>
                    <div class="cs-metric-value">{assessment['suggested_inspection_interval_days']} days</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c3:
            st.markdown(
                f"""
                <div class="cs-metric-card">
                    <div class="cs-metric-label">Next Suggested Check</div>
                    <div class="cs-metric-value" style="font-size: 1.5rem;">{assessment['suggested_next_inspection_date']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

        # Assessment Details
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown('<div class="cs-section-header">Observed Changes</div>', unsafe_allow_html=True)
            if assessment["observed_changes"]:
                for item in assessment["observed_changes"]:
                    st.markdown(
                        f"""
                        <div class="cs-card" style="padding: 0.75rem 1rem;">
                            <div style="display: flex; gap: 0.5rem;">
                                <span style="color: {palette['accent']}; font-size: 1rem; margin-top: 0.1rem;">•</span>
                                <span style="font-size: 0.875rem;">{item}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f"""
                    <div class="cs-card" style="padding: 1.5rem; text-align: center; color: {palette['text_secondary']};">
                        No significant changes observed
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="cs-section-header">Potential Risk Indicators</div>', unsafe_allow_html=True)
            if assessment["risk_indicators"]:
                for risk in assessment["risk_indicators"]:
                    st.markdown(
                        f"""
                        <div class="cs-card" style="padding: 0.75rem 1rem; border-color: {palette['warning_border']}; background: {palette['warning_bg']};">
                            <div style="display: flex; gap: 0.5rem;">
                                <span style="color: {palette['warning']}; font-size: 1rem; margin-top: 0.1rem;">⚠</span>
                                <span style="font-size: 0.875rem;">{risk}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f"""
                    <div class="cs-card" style="padding: 1.5rem; text-align: center; color: {palette['text_secondary']};">
                        No risk indicators identified
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_right:
            st.markdown('<div class="cs-section-header">Recommended Follow-Up Actions</div>', unsafe_allow_html=True)
            if assessment["recommended_follow_up_actions"]:
                for act in assessment["recommended_follow_up_actions"]:
                    st.markdown(
                        f"""
                        <div class="cs-card" style="padding: 0.75rem 1rem; border-color: {palette['info_border']}; background: {palette['info_bg']};">
                            <div style="display: flex; gap: 0.5rem;">
                                <span style="color: {palette['info']}; font-size: 1rem; margin-top: 0.1rem;">→</span>
                                <span style="font-size: 0.875rem;">{act}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f"""
                    <div class="cs-card" style="padding: 1.5rem; text-align: center; color: {palette['text_secondary']};">
                        No follow-up actions recommended
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("Configurable Thresholds (from settings.json)", expanded=False):
                st.json(assessment["thresholds_used"])

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Maintenance History Log
    st.markdown('<div class="cs-section-header">Maintenance History Log</div>', unsafe_allow_html=True)

    with st.form("log_maintenance_form", border=False):
        c1, c2, c3 = st.columns(3)
        log_sid = c1.selectbox("Structure ID", structure_ids if structure_ids else ["STRUCT-001"])
        log_date = c2.text_input("Date", value=datetime.now().strftime("%Y-%m-%d"))
        log_by = c3.text_input("Verified By", placeholder="Engineer / Inspector Name")
        action_taken = st.text_input("Action Taken", placeholder="e.g., Epoxy crack sealing / physical width gauge check")
        log_notes = st.text_area("Notes", height=80)
        
        if st.form_submit_button("Add Maintenance Entry", type="primary", use_container_width=True):
            if not log_sid.strip() or not action_taken.strip():
                st.error("Structure ID and Action Taken are required.")
            else:
                entry = store.add_maintenance_entry(log_sid, action_taken, log_by or "Unspecified", log_date, log_notes)
                st.success(f"Recorded maintenance entry `{entry['entry_id']}`.")
                st.rerun()

    if maint_log:
        st.dataframe(pd.DataFrame(maint_log), width="stretch", hide_index=True)
    else:
        st.info("No maintenance history entries recorded yet.")