"""Dashboard section - Engineering overview with metrics, activity, and workflow."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.segmentation.inference import get_unet_checkpoint_status
from webapp.utils import get_monitoring_store, load_sample_catalog


def render_dashboard(palette: dict[str, str], on_navigate) -> None:
    """Render the main engineering dashboard."""
    # Page header
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Overview of inspection activity, model readiness, and monitoring status.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load data
    unet_status = get_unet_checkpoint_status()
    samples = load_sample_catalog()
    store = get_monitoring_store()
    structures = store.list_structures()
    inspections = store.list_inspections()

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Total Inspections</div>
                <div class="cs-metric-value">{len(inspections)}</div>
                <div class="cs-metric-delta neutral">Across {len(structures)} structure(s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Structures Monitored</div>
                <div class="cs-metric-value">{len(structures)}</div>
                <div class="cs-metric-delta neutral">Active monitoring sessions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        model_ready = "Ready" if unet_status["available"] else "Pending"
        delta_class = "positive" if unet_status["available"] else "warn"
        delta_text = f"v{unet_status['model_version'].split('-')[-1]} · {unet_status['size_mb']} MB" if unet_status["available"] else "Checkpoint not found"
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Primary U-Net Model</div>
                <div class="cs-metric-value">{model_ready}</div>
                <div class="cs-metric-delta {delta_class}">{delta_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="cs-metric-card">
                <div class="cs-metric-label">Sample Library</div>
                <div class="cs-metric-value">{len(samples)}</div>
                <div class="cs-metric-delta neutral">Built-in concrete images</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)

    # Main content grid
    left_col, right_col = st.columns([2, 1])

    with left_col:
        # Model Information Card
        st.markdown('<div class="cs-section-header">Primary Segmentation Model</div>', unsafe_allow_html=True)
        
        if unet_status["available"]:
            badge_class = "cs-badge-ok"
            badge_text = f"READY · {unet_status['size_mb']} MB"
            status_color = palette['success']
        else:
            badge_class = "cs-badge-warn"
            badge_text = "WEIGHTS PENDING"
            status_color = palette['warning']

        st.markdown(
            f"""
            <div class="cs-card">
                <div class="cs-card-header">
                    <div>
                        <div class="cs-card-title">CrackUNet</div>
                        <div class="cs-card-subtitle">{unet_status['model_version']} · {unet_status['model_role']}</div>
                    </div>
                    <span class="cs-badge {badge_class}">{badge_text}</span>
                </div>
                <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; margin-top: 0.5rem;">
                    <div>
                        <div style="font-size: 0.75rem; color: {palette['muted']}; text-transform: uppercase; letter-spacing: 0.05em;">Input Resolution</div>
                        <div style="font-weight: 600;">{unet_status['input_size'][1]} × {unet_status['input_size'][0]} px</div>
                    </div>
                    <div>
                        <div style="font-size: 0.75rem; color: {palette['muted']}; text-transform: uppercase; letter-spacing: 0.05em;">Validation Dice / IoU</div>
                        <div style="font-weight: 600;">{unet_status['val_dice']} / {unet_status['val_iou']}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.75rem; color: {palette['muted']}; text-transform: uppercase; letter-spacing: 0.05em;">Precision / Recall</div>
                        <div style="font-weight: 600;">{unet_status['val_precision']} / {unet_status['val_recall']}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.75rem; color: {palette['muted']}; text-transform: uppercase; letter-spacing: 0.05em;">Best Epoch</div>
                        <div style="font-weight: 600;">{unet_status['epoch']}</div>
                    </div>
                </div>
                <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid {palette['border']}; font-size: 0.8rem; color: {palette['text_secondary']};">
                    Validation-only macro metrics at original image resolution (129 images). No independent test evaluation performed.
                    v2 is the selected candidate; v1 remains the baseline.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Recent Inspection Activity
        st.markdown('<div class="cs-section-header">Recent Inspection Activity</div>', unsafe_allow_html=True)
        
        if inspections:
            recent = inspections[-5:]  # Last 5
            recent.reverse()  # Most recent first
            
            activity_rows = []
            for insp in recent:
                dt = insp.get('inspection_date', '')
                try:
                    dt_obj = datetime.fromisoformat(dt.replace('Z', '+00:00'))
                    dt_str = dt_obj.strftime('%Y-%m-%d %H:%M')
                except:
                    dt_str = dt
                
                status = "Cracked" if insp.get('crack_detected') else "Clean" if insp.get('crack_detected') is False else "Unknown"
                status_class = "positive" if insp.get('crack_detected') else "neutral"
                
                activity_rows.append({
                    "Date": dt_str,
                    "Structure": insp.get('structure_id', 'N/A'),
                    "Location": insp.get('inspection_location', 'N/A'),
                    "Status": status,
                    "Area (px)": f"{insp.get('crack_pixel_area', 0):,}" if insp.get('crack_pixel_area') else "—",
                    "Model": insp.get('model_version', 'N/A'),
                })
            
            df = pd.DataFrame(activity_rows)
            st.dataframe(df, width="stretch", hide_index=True, column_config={
                "Status": st.column_config.TextColumn("Status", help="Crack detection result"),
            })
        else:
            st.markdown(
                f"""
                <div class="cs-card" style="text-align: center; padding: 3rem 2rem;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">📭</div>
                    <div style="font-size: 1rem; font-weight: 500; color: {palette['text']}; margin-bottom: 0.5rem;">No inspections recorded</div>
                    <div style="font-size: 0.875rem; color: {palette['text_secondary']}; margin-bottom: 1.5rem;">Start your first inspection to see activity here.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        # Inspection Workflow
        st.markdown('<div class="cs-section-header">Inspection Workflow</div>', unsafe_allow_html=True)
        
        workflow_steps = [
            ("1", "Upload Image", "Load a concrete surface photograph or select a sample", "Image Upload and Inspection"),
            ("2", "Segmentation", "Run U-Net to detect and segment cracks", "Crack Segmentation"),
            ("3", "Measurements", "Calibrate scale and quantify crack geometry", "Crack Measurements"),
            ("4", "Monitor", "Save to tracking and compare over time", "Crack Monitoring"),
            ("5", "Report", "Generate professional PDF inspection report", "Reports"),
        ]
        
        for num, title, desc, section in workflow_steps:
            is_current = section == "Dashboard"
            st.markdown(
                f"""
                <div class="cs-card" style="padding: 1rem; display: flex; gap: 1rem; align-items: flex-start;">
                    <div style="width: 28px; height: 28px; border-radius: 50%; background: {palette['accent_soft']}; color: {palette['accent']}; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.8rem; flex-shrink: 0; margin-top: 2px;">{num}</div>
                    <div style="flex: 1;">
                        <div style="font-weight: 600; font-size: 0.9rem;">{title}</div>
                        <div style="font-size: 0.75rem; color: {palette['text_secondary']}; margin-top: 0.25rem;">{desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        
        # Quick actions
        st.markdown('<div class="cs-subsection-header">Quick Actions</div>', unsafe_allow_html=True)
        
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("New Inspection", type="primary", use_container_width=True):
                on_navigate("Image Upload and Inspection")
        with col_b:
            if st.button("View Samples", use_container_width=True):
                on_navigate("Image Upload and Inspection")

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

        # Model Registry
        st.markdown('<div class="cs-section-header">Model Registry</div>', unsafe_allow_html=True)
        
        from src.config import load_settings
        cfg = load_settings()
        model_registry = cfg.get("segmentation_models", {})
        
        for role in ("candidate", "baseline"):
            entry = model_registry.get(role)
            if not entry:
                continue
            metrics = entry.get("validation_metrics", {})
            
            st.markdown(
                f"""
                <div class="cs-card" style="padding: 1rem;">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                        <div>
                            <div style="font-weight: 600; font-size: 0.875rem;">{entry.get('model_version', 'Unknown')}</div>
                            <div style="font-size: 0.7rem; color: {palette['muted']}; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.25rem;">{entry.get('role', role)}</div>
                        </div>
                        <span class="cs-badge cs-badge-info">Registered</span>
                    </div>
                    <div style="margin-top: 0.75rem; display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem; font-size: 0.75rem;">
                        <div><span style="color: {palette['muted']};">Input:</span> <span style="font-weight: 500;">{' × '.join(map(str, entry.get('input_size', [])))} px</span></div>
                        <div><span style="color: {palette['muted']};">Epoch:</span> <span style="font-weight: 500;">{entry.get('best_epoch', 'N/A')}</span></div>
                        <div><span style="color: {palette['muted']};">Dice:</span> <span style="font-weight: 500;">{metrics.get('dice', '—')}</span></div>
                        <div><span style="color: {palette['muted']};">IoU:</span> <span style="font-weight: 500;">{metrics.get('iou', '—')}</span></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div style="font-size: 0.75rem; color: {palette['muted']}; margin-top: 0.5rem;">
                Classification benchmarks (ResNet-50, MobileNetV2, EfficientNet-B0) available in Image Upload section.
            </div>
            """,
            unsafe_allow_html=True,
        )