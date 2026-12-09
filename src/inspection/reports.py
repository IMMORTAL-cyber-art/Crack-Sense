"""
Structured inspection report builder and exporters (JSON, Markdown, HTML, optional PDF).
Never fabricates missing measurements or unverified accuracy figures.
"""

from __future__ import annotations

from datetime import datetime
import html
import json
from typing import Any


def is_pdf_export_available() -> bool:
    """Return True if fpdf2 is installed for direct PDF export."""
    try:
        import fpdf  # noqa: F401
        return True
    except ImportError:
        return False


def build_inspection_report_payload(
    image_meta: dict[str, Any] | None = None,
    segmentation_result: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    classification_result: dict[str, Any] | None = None,
    maintenance_assessment: dict[str, Any] | None = None,
    monitoring_comparison: dict[str, Any] | None = None,
    ndt_records: list[dict[str, Any]] | None = None,
    inspector_notes: str = "",
) -> dict[str, Any]:
    """Assemble a clean, JSON-serializable inspection report dictionary."""
    seg_summary = None
    if segmentation_result is not None:
        seg_summary = {
            "model_version": segmentation_result.get("model_version"),
            "model_role": segmentation_result.get("model_role"),
            "checkpoint_path": segmentation_result.get("checkpoint_path"),
            "input_resolution": segmentation_result.get("input_resolution"),
            "crack_present": segmentation_result.get("crack_present"),
            "classification_from_mask": segmentation_result.get("classification_from_mask"),
            "segmentation_confidence_percent": segmentation_result.get("segmentation_confidence_percent"),
            "crack_pixel_confidence_percent": segmentation_result.get("crack_pixel_confidence_percent"),
            "threshold": segmentation_result.get("threshold"),
            "inference_ms": segmentation_result.get("inference_ms"),
        }

    meas_summary = None
    if measurements is not None:
        meas_summary = {k: v for k, v in measurements.items() if k != "components"}
        meas_summary["component_count"] = len(measurements.get("components", []))

    comp_summary = None
    if monitoring_comparison is not None:
        comp_summary = {
            k: v
            for k, v in monitoring_comparison.items()
            if k not in {"aligned_previous_image", "aligned_previous_mask"}
        }

    return {
        "report_title": "Crack Sense — Structural Concrete Crack Inspection Report",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "disclaimer": (
            "Preliminary AI-assisted inspection report. Surface photographs cannot determine internal crack depth. "
            "All findings must be verified by a qualified structural engineer."
        ),
        "image_metadata": image_meta,
        "segmentation_summary": seg_summary,
        "measurements": meas_summary,
        "classification_summary": classification_result,
        "monitoring_comparison": comp_summary,
        "preventive_maintenance": maintenance_assessment,
        "ndt_records": ndt_records or [],
        "inspector_notes": inspector_notes.strip(),
    }


def render_report_markdown(payload: dict[str, Any]) -> str:
    """Format a report payload as clean Markdown."""
    lines = [
        f"# {payload['report_title']}",
        f"**Generated:** {payload['generated_at']}",
        "",
        f"> **Disclaimer:** {payload['disclaimer']}",
        "",
    ]

    meta = payload.get("image_metadata")
    if meta:
        lines.extend([
            "## 1. Image Metadata & Modality",
            f"- **Filename:** {meta.get('filename', 'N/A')}",
            f"- **Format:** {meta.get('format', 'N/A')}",
            f"- **Original Dimensions:** {meta.get('original_width', '?')} x {meta.get('original_height', '?')} px",
            f"- **Modality:** {meta.get('modality', 'Unspecified')}",
            f"- **Lighting Condition:** {meta.get('lighting_condition', 'Unspecified')}",
            f"- **RGB Model Validated for Modality:** {meta.get('validated_for_rgb_model', False)}",
        ])
        for w in meta.get("warnings", []):
            lines.append(f"- **Warning:** {w}")
        lines.append("")

    seg = payload.get("segmentation_summary")
    if seg:
        lines.extend(line for line in [
            "## 2. U-Net Segmentation Summary",
            f"- **Model Version:** {seg.get('model_version')}",
            f"- **Model Role:** {seg.get('model_role')}" if seg.get("model_role") else "",
            f"- **Checkpoint:** {seg.get('checkpoint_path')}" if seg.get("checkpoint_path") else "",
            f"- **Input Resolution:** {seg.get('input_resolution')} px" if seg.get("input_resolution") else "",
            f"- **Crack Detected (from mask):** {seg.get('classification_from_mask')}",
            f"- **Probability Threshold:** {seg.get('threshold')}" if seg.get("threshold") is not None else "",
            f"- **Mean Predicted-Class Probability (uncalibrated):** {seg.get('segmentation_confidence_percent')}%" if seg.get("segmentation_confidence_percent") is not None else "",
            f"- **Inference Time:** {seg.get('inference_ms')} ms" if seg.get("inference_ms") is not None else "",
            "",
        ] if line != "")

    meas = payload.get("measurements")
    if meas:
        lines.extend([
            "## 3. Crack Measurements",
            f"- **Calibration Status:** {meas.get('unit_mode')}",
            f"- **Crack Area:** {meas.get('crack_pixel_area')} px^2 ({meas.get('crack_area_ratio_percent')}%)",
            f"- **Crack Length (px):** {meas.get('crack_length_px')} px",
            f"- **Average Width (px):** {meas.get('avg_crack_width_px')} px",
            f"- **Maximum Width (px):** {meas.get('max_crack_width_px')} px",
            f"- **Crack Count:** {meas.get('crack_count')}",
            f"- **Pixel Crack Density (skeleton length / image pixel area, px^-1):** {meas.get('crack_density_px_per_px2')}",
            f"- **Crack Depth:** {meas.get('crack_depth_note', 'Unavailable from surface photograph')}",
        ])
        if meas.get("calibrated"):
            lines.extend([
                f"- **Scale:** {meas.get('mm_per_pixel')} mm/px",
                f"- **Calibrated Area:** {meas.get('crack_area_mm2')} mm^2",
                f"- **Calibrated Length:** {meas.get('crack_length_mm')} mm",
                f"- **Calibrated Avg Width:** {meas.get('avg_crack_width_mm')} mm",
                f"- **Calibrated Max Width:** {meas.get('max_crack_width_mm')} mm",
                f"- **Calibrated Crack Density:** {meas.get('crack_density_m_per_m2')} m/m^2",
            ])
        lines.append("")

    cls_res = payload.get("classification_summary")
    if cls_res:
        lines.extend([
            "## 4. Reference Classification Model Output",
            f"- **Model:** {cls_res.get('model_name')}",
            f"- **Prediction:** {cls_res.get('predicted_class')} ({cls_res.get('confidence', 0):.2f}%)",
            "",
        ])

    maint = payload.get("preventive_maintenance")
    if maint:
        lines.extend([
            "## 5. Preventive Maintenance Assessment (Preliminary)",
            f"- **Condition:** {maint.get('current_condition')}",
            f"- **Suggested Inspection Interval:** Every {maint.get('suggested_inspection_interval_days')} days (next: {maint.get('suggested_next_inspection_date')})",
        ])
        for obs in maint.get("observed_changes", []):
            lines.append(f"- **Observed Change:** {obs}")
        for risk in maint.get("risk_indicators", []):
            lines.append(f"- **Risk Indicator:** {risk}")
        for act in maint.get("recommended_follow_up_actions", []):
            lines.append(f"- **Recommended Action:** {act}")
        lines.append("")

    ndt = payload.get("ndt_records") or []
    if ndt:
        lines.append("## 6. NDT Inspection Records")
        for idx, rec in enumerate(ndt, start=1):
            demo_tag = " [DEMO DATA]" if rec.get("is_demo_data") else ""
            lines.append(
                f"- **Record {idx} ({rec.get('measurement_method')}{demo_tag}):** "
                f"Location={rec.get('crack_location')}, Depth={rec.get('crack_depth')} {rec.get('crack_depth_unit') or ''}, "
                f"Width={rec.get('crack_width')} {rec.get('crack_width_unit') or ''}, "
                f"Assessment={rec.get('severity_assessment')}"
            )
        lines.append("")

    if payload.get("inspector_notes"):
        lines.extend(["## 7. Inspector Notes", payload["inspector_notes"], ""])

    return "\n".join(lines)


def render_report_html(payload: dict[str, Any]) -> str:
    """Render a standalone printable HTML version of the inspection report."""
    md_text = render_report_markdown(payload)
    escaped = html.escape(md_text).replace("\n", "<br/>\n")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        "<title>Crack Sense Inspection Report</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:2rem auto;line-height:1.5;color:#111;}"
        "pre{white-space:pre-wrap;}</style></head>"
        f"<body><div>{escaped}</div></body></html>"
    )


def render_report_pdf_bytes(payload: dict[str, Any]) -> bytes:
    """Render PDF bytes via fpdf2 when installed."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    text = render_report_markdown(payload)
    for line in text.splitlines():
        safe_line = line.encode("latin-1", "replace").decode("latin-1")
        if line.startswith("# "):
            pdf.set_font("Helvetica", style="B", size=15)
            pdf.multi_cell(0, 8, safe_line[2:])
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=12)
            pdf.multi_cell(0, 7, safe_line[3:])
            pdf.set_font("Helvetica", size=11)
        else:
            pdf.multi_cell(0, 6, safe_line or " ")
    out = pdf.output(dest="S")
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
