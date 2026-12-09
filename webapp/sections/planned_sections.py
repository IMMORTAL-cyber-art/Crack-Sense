"""
ORPHANED / DEAD CODE — NOT IMPORTED OR ROUTED BY webapp/app.py.

Retained for historical reference only. The active navigation is defined by
NAV_SECTIONS in webapp/app.py and the render_* functions in the sibling section
modules. This module (and its "Phase 3-5 will be implemented" notes) is stale
and must not be treated as a description of current functionality.

Structured views for Phase 3-5 CrackSense sections.
Presents real repository artifacts/configurations without fabricating metrics,
fake NDT readings, or simulated dam inspection histories.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.segmentation.unet import DEFAULT_UNET_CHECKPOINT, is_segmentation_available
from webapp.utils import get_checkpoint_inventory


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def render_segmentation_section() -> None:
    st.markdown('<div class="cs-section-header">Crack Segmentation &amp; Quantification</div>', unsafe_allow_html=True)
    seg_ready = is_segmentation_available()

    if not seg_ready:
        st.warning(
            "Pixel-level crack segmentation is **not yet operational** because no trained U-Net weights file "
            f"(`{DEFAULT_UNET_CHECKPOINT.name}`) exists yet."
        )
    else:
        st.success("Trained U-Net segmentation checkpoint detected.")

    st.markdown(
        """
        <div class="cs-card">
            <div class="cs-card-label">Phase 3 Architecture &amp; Measurement Specification</div>
            <ul style="margin:0.4rem 0 0 1.1rem;">
                <li><b>Model Architecture:</b> 4-level encoder-decoder U-Net implemented in <code>src/segmentation/unet.py</code> (<code>CrackUNet</code>).</li>
                <li><b>Training Requirement:</b> Requires a verified pixel-annotated crack mask dataset (binary masks). METU and SDNET2018 only provide image-level labels and cannot train U-Net.</li>
                <li><b>Pixel-Based Metrics Supported:</b> Crack pixel area, crack area ratio (%), medial-axis length (px), average &amp; maximum crack width (px).</li>
                <li><b>Physical Calibration Rule:</b> Millimetre / square-millimetre metrics are computed <b>only</b> when an explicit <code>mm_per_pixel</code> scale calibration is provided.</li>
                <li><b>Strict Boundary:</b> Grad-CAM heatmaps are never used as a substitute for segmentation masks.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_benchmark_section() -> None:
    st.markdown('<div class="cs-section-header">Model Benchmark &amp; Validation</div>', unsafe_allow_html=True)
    st.markdown("#### 1. Existing METU Concrete Checkpoint Metadata")
    st.caption("Actual saved checkpoint metadata from `models/*.pth` (METU dataset, 28k train / 6k val / 6k test split).")
    inventory = get_checkpoint_inventory()
    st.dataframe(pd.DataFrame(inventory), width="stretch", hide_index=True)

    st.markdown("#### 2. Controlled 1,000-Image Experimental Pipeline (Guide Change 1)")
    benchmark_json = PROJECT_ROOT / "outputs" / "benchmarks" / "benchmark_1000_results.json"
    if benchmark_json.is_file():
        with open(benchmark_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        st.success(f"Loaded verified benchmark results for dataset: **{data.get('dataset_label')}**")
        st.dataframe(pd.DataFrame(data.get("results", [])), width="stretch", hide_index=True)
    else:
        st.info(
            "Controlled 1,000-image benchmark has not been executed yet (`outputs/benchmarks/benchmark_1000_results.json` not found). "
            "Configurable script `src/experiments/benchmark_1000.py` is ready for Phase 3 execution once the target dataset is confirmed."
        )
        st.code(
            "python -m src.experiments.benchmark_1000 \\\n"
            "  --data-dir <DATASET_FOLDER> \\\n"
            "  --dataset-label <DATASET_NAME> \\\n"
            "  --sample-size 1000 --epochs 10 --batch-size 32",
            language="bash",
        )


def render_dam_monitoring_section() -> None:
    st.markdown('<div class="cs-section-header">Dam Monitoring &amp; Inspection Methods</div>', unsafe_allow_html=True)
    st.info("Phase 4 educational & inspection-workflow module (no live drone/satellite feed is claimed).")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="cs-card">
                <div class="cs-card-label">Method 1</div>
                <div class="cs-card-value">Physical Visual Inspection</div>
                <p style="font-size:0.88rem; margin-top:0.5rem;">
                    Close-range walkdown of spillway, crest, and downstream face with crack comparators, DSLR photos, and reference scale bars.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="cs-card">
                <div class="cs-card-label">Method 2</div>
                <div class="cs-card-value">Drone / UAV Photography</div>
                <p style="font-size:0.88rem; margin-top:0.5rem;">
                    High-resolution orthomosaic and oblique capture of steep/inaccessible dam faces with GSD-based spatial calibration.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="cs-card">
                <div class="cs-card-label">Method 3</div>
                <div class="cs-card-value">Satellite InSAR / Optical</div>
                <p style="font-size:0.88rem; margin-top:0.5rem;">
                    Macro-scale crest settlement and deformation trend tracking across reservoir loading seasons (mm-scale displacement, not hairline cracks).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_preventive_maintenance_section() -> None:
    st.markdown('<div class="cs-section-header">Preventive Maintenance Planning</div>', unsafe_allow_html=True)
    st.warning(
        "Phase 4 module: Maintenance recommendations provide inspection-support guidance only — not certified dam safety decisions. "
        "No fabricated historical crack records are displayed."
    )
    st.markdown(
        """
        <div class="cs-card">
            <div class="cs-card-label">Planned Inspection-Support Criteria</div>
            <ul style="margin:0.4rem 0 0 1.1rem;">
                <li><b>Inspection Log Ingestion:</b> User-recorded/CSV inspection entries with timestamp and surface zone.</li>
                <li><b>Severity Classification:</b> Based on verified classification, calibrated crack width (when available), and seepage notes.</li>
                <li><b>Preventive Maintenance Schedule:</b> Priority tiers and recommended inspection intervals rendered when real log entries exist.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ndt_section() -> None:
    st.markdown('<div class="cs-section-header">NDT &amp; Sensor Testing Reference</div>', unsafe_allow_html=True)
    st.warning(
        "Ordinary RGB surface photographs cannot measure internal crack depth, subsurface voids, or physical stress. "
        "This module documents physical NDT methods and prepares CSV telemetry processing for Phase 4."
    )
    methods = [
        ("Ground Penetrating Radar (GPR)", "Electromagnetic wave reflection at dielectric interfaces", "Subsurface voids, rebar cover depth, moisture/delamination", "Two-way travel time: d = (c * t) / (2 * sqrt(er))"),
        ("Ultrasonic Pulse Velocity (UPV)", "High-frequency acoustic pulse transit time across concrete", "Internal crack depth estimation, concrete homogeneity", "Velocity V = L / t; crack depth Tc via indirect surface transit"),
        ("Acoustic Emission + Displacement", "Passive elastic stress-wave sensing + LVDT/crackmeters", "Active crack propagation under hydrostatic load changes", "Event rate, cumulative energy, crack-opening displacement (mm)"),
        ("Fibre Optic Sensors (FBG / DFOS)", "Bragg wavelength shift / distributed Brillouin strain sensing", "Continuous distributed strain & thermal crack initiation", "Delta lambda_B / lambda_B = (1 - p_e)*epsilon + alpha_T*Delta T"),
    ]
    df = pd.DataFrame(methods, columns=["Method", "Working Principle", "Target Structural Info", "Key Engineering Formula / Parameter"])
    st.dataframe(df, width="stretch", hide_index=True)


def render_report_section() -> None:
    st.markdown('<div class="cs-section-header">Inspection Report / PDF Export</div>', unsafe_allow_html=True)
    analysis_key = st.session_state.get("current_analysis_key")
    cached = st.session_state.get("analysis_cache", {})
    if analysis_key and analysis_key in cached:
        pred = cached[analysis_key]["prediction_result"]
        st.info(
            f"Active inspection ready for export (Phase 5): **{pred['model_name']}** -> "
            f"**{pred['predicted_class']}** ({pred['confidence']:.2f}%). "
            "Multi-page PDF generation (`src/inspection/pdf_report.py`) will be implemented in Phase 5."
        )
    else:
        st.info("Run an image analysis in the **Crack Detection Workspace** first. Multi-page PDF export will be built in Phase 5.")


def render_dataset_info_section() -> None:
    st.markdown('<div class="cs-section-header">Dataset &amp; Project Information</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="cs-card">
            <div class="cs-card-label">Verified Dataset Traceability</div>
            <ul style="margin:0.4rem 0 0 1.1rem;">
                <li><b>METU Concrete Crack Dataset:</b> 40,000 images (20,000 Positive / 20,000 Negative), tracked via group-stratified <code>datasets/metu_split_manifest.json</code> (28,000 train / 6,000 val / 6,000 test, zero cross-split MD5 leakage). Used to train ResNet-50, MobileNetV2, and EfficientNet-B0.</li>
                <li><b>SDNET2018 Concrete Benchmark:</b> 56,092 images across Bridge Decks, Walls, and Pavements. Six representative samples are stored in <code>assets/samples/</code> strictly as non-dam concrete samples.</li>
                <li><b>Dam-Specific Dataset:</b> Pending verified dam-crack dataset integration (Phase 3). Existing METU/SDNET2018 models are never misrepresented as dam-trained.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
