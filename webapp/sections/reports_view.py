"""Saved-record visual inspection report preview, generation and export."""

from __future__ import annotations

import base64
import io
import json as _json
import zipfile
from datetime import datetime
import json
from pathlib import Path

import streamlit as st

from src.inspection import build_inspection_report_payload, render_report_html, render_report_markdown
from src.inspection.visual_report import render_visual_inspection_pdf
from webapp.utils import get_monitoring_store


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"


def _safe_filename_part(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value)


def _saved_report_payload(record: dict, structure: dict, evidence: dict) -> dict:
    meta = {
        **(record.get("extra_metadata") or {}),
        "filename": (record.get("extra_metadata") or {}).get("original_filename"),
        "format": (record.get("extra_metadata") or {}).get("original_format"),
        "original_width": (record.get("extra_metadata") or {}).get("original_width"),
        "original_height": (record.get("extra_metadata") or {}).get("original_height"),
        "modality": record.get("modality"),
        "lighting_condition": record.get("lighting_condition"),
    }
    segmentation = {
        "model_version": record.get("model_version"),
        "model_role": record.get("model_role"),
        "checkpoint_path": record.get("model_checkpoint"),
        "input_resolution": record.get("input_resolution"),
        "threshold": record.get("probability_threshold"),
        "inference_ms": record.get("inference_ms"),
        "crack_present": record.get("crack_detected"),
        "classification_from_mask": (
            "Not recorded" if record.get("crack_detected") is None
            else "Cracked" if record.get("crack_detected")
            else "Non-cracked"
        ),
    } if record.get("model_version") else None
    measurements = {
        key: record.get(key) for key in (
            "calibrated", "unit_mode", "mm_per_pixel", "crack_pixel_area", "crack_area_ratio_percent",
            "crack_length_px", "avg_crack_width_px", "max_crack_width_px", "crack_count",
            "crack_density_px_per_px2", "crack_area_mm2", "crack_length_mm", "avg_crack_width_mm",
            "max_crack_width_mm", "crack_density_m_per_m2", "crack_depth_note",
        ) if key in record
    }
    return build_inspection_report_payload(
        image_meta=meta,
        segmentation_result=segmentation,
        measurements=measurements,
        maintenance_assessment=None,
        inspector_notes=record.get("inspection_notes", ""),
    ) | {
        "inspection_id": record.get("inspection_id"),
        "inspection_date": record.get("inspection_date"),
        "structure": structure,
        "saved_evidence": {key: value is not None for key, value in evidence.items()},
    }


def render_reports(palette: dict[str, str], on_navigate) -> None:
    """Render professional reports exclusively from saved inspection records."""
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Select a saved inspection to review its archived image, mask, model evidence and measurements. Opening a report never reruns segmentation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    store = get_monitoring_store()
    records = store.list_inspections()
    if not records:
        st.info("No archived inspections yet. You can still generate and download a PDF directly from any completed inspection.")
        if st.button("Open Crack Monitoring", type="primary"):
            on_navigate("Crack Monitoring")
        return

    structures = {item["structure_id"]: item for item in store.list_structures()}
    record_by_id = {record["inspection_id"]: record for record in records}
    chosen_id = st.selectbox(
        "Saved inspection",
        list(reversed(list(record_by_id))),
        format_func=lambda inspection_id: (
            f"{record_by_id[inspection_id].get('inspection_date', 'Date not recorded')} · "
            f"{structures.get(record_by_id[inspection_id].get('structure_id'), {}).get('name', record_by_id[inspection_id].get('structure_id'))} · "
            f"{inspection_id}"
        ),
        key="visual_report_inspection_id",
    )
    record = record_by_id[chosen_id]
    structure = structures.get(record.get("structure_id"), {})
    evidence = store.load_inspection_report_assets(record)
    payload = _saved_report_payload(record, structure, evidence)

    st.markdown('<div class="cs-section-header">Inspection Summary</div>', unsafe_allow_html=True)
    st.write(f"**{structure.get('name') or record.get('structure_id') or 'Structure not recorded'}** · {record.get('inspection_location') or 'Location not recorded'}")
    st.write(f"Inspection **{chosen_id}** · {record.get('inspection_date') or 'Date/time not recorded'}")
    preview_cols = st.columns(2)
    if evidence.get("original_image") is not None:
        preview_cols[0].image(evidence["original_image"], caption="Saved original inspection photograph", width="stretch")
    else:
        preview_cols[0].warning("Saved original image is missing or unreadable.")
    if evidence.get("overlay") is not None:
        preview_cols[1].image(evidence["overlay"], caption="Archived crack overlay", width="stretch")
    else:
        preview_cols[1].info("No overlay was archived for this inspection; no prediction will be regenerated.")

    visual_keys = [
        ("probability_visualization", "Saved probability visualization (uncalibrated)"),
        ("skeleton_visualization", "Saved skeleton visualization"),
        ("width_visualization", "Saved pixel-width visualization"),
    ]
    available_visuals = [(key, label) for key, label in visual_keys if evidence.get(key) is not None]
    if available_visuals:
        cols = st.columns(len(available_visuals))
        for col, (key, label) in zip(cols, available_visuals):
            col.image(evidence[key], caption=label, width="stretch")

    metrics = payload.get("measurements") or {}
    metric_rows = [
        ("Crack area", metrics.get("crack_pixel_area"), "px²"),
        ("Area ratio", metrics.get("crack_area_ratio_percent"), "%"),
        ("Skeleton length", metrics.get("crack_length_px"), "px"),
        ("Average width", metrics.get("avg_crack_width_px"), "px"),
        ("Maximum width", metrics.get("max_crack_width_px"), "px"),
        ("Crack count", metrics.get("crack_count"), ""),
    ]
    st.markdown('<div class="cs-section-header">Saved Measurements</div>', unsafe_allow_html=True)
    st.dataframe(
        [{"Measurement": label, "Saved value": "Not recorded" if value is None else f"{value} {unit}".strip()} for label, value, unit in metric_rows],
        hide_index=True,
        width="stretch",
    )
    if record.get("calibrated") and record.get("mm_per_pixel"):
        st.success(f"Saved calibration: {record['mm_per_pixel']} mm/px. Physical values may be included in the report.")
    else:
        st.info("No valid saved scale calibration. The report will contain pixel measurements only.")

    md_report = render_report_markdown(payload)
    with st.expander("Text report preview", expanded=False):
        st.markdown(md_report)

    st.markdown('<div class="cs-section-header">Generate or Reopen PDF</div>', unsafe_allow_html=True)
    if st.button("Generate & Download Report (no permanent save)", type="primary", key="generate_visual_report"):
        try:
            gc = st.session_state.get("upload_gradcam_overlay") or st.session_state.get("gradcam_overlay")
            if gc is not None:
                evidence = dict(evidence)
                evidence["gradcam"] = gc
            pdf_bytes = render_visual_inspection_pdf(record, structure, evidence)
            st.session_state["visual_report_pdf_bytes"] = pdf_bytes
            st.session_state["visual_report_pdf_name"] = f"{_safe_filename_part(chosen_id)}_inspection_report.pdf"
            st.success("PDF generated in memory. Use the download button below.")
        except Exception as exc:
            st.error(f"Could not generate the PDF report: {exc}")

    pdf_bytes = st.session_state.get("visual_report_pdf_bytes")
    if pdf_bytes:
        st.download_button("Download PDF report", data=pdf_bytes, file_name=st.session_state.get("visual_report_pdf_name","report.pdf"), mime="application/pdf")

    st.markdown('<div class="cs-section-header">Save Inspection (Local Archive)</div>', unsafe_allow_html=True)
    st.caption("Downloads a complete local copy. No permanent cloud history is created.")
    if st.button("Save Inspection (download ZIP)", key="save_inspection_zip"):
        try:
            pdf_data = render_visual_inspection_pdf(record, structure, evidence)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("report.pdf", pdf_data)
                zf.writestr("metadata.json", _json.dumps(payload, indent=2, default=str))
                if evidence.get("original_image") is not None:
                    from io import BytesIO as B
                    imgbuf = B()
                    evidence["original_image"].save(imgbuf, format="PNG")
                    zf.writestr("original.png", imgbuf.getvalue())
                if evidence.get("overlay") is not None:
                    from io import BytesIO as B
                    imgbuf = B()
                    evidence["overlay"].save(imgbuf, format="PNG")
                    zf.writestr("overlay.png", imgbuf.getvalue())
            buf.seek(0)
            st.session_state["inspection_zip_bytes"] = buf.getvalue()
            st.session_state["inspection_zip_name"] = f"{_safe_filename_part(chosen_id)}_inspection.zip"
            st.success("ZIP archive generated in memory.")
        except Exception as exc:
            st.error(f"Could not create ZIP archive: {exc}")
    zip_bytes = st.session_state.get("inspection_zip_bytes")
    if zip_bytes:
        st.download_button("Download inspection ZIP", data=zip_bytes, file_name=st.session_state.get("inspection_zip_name","inspection.zip"), mime="application/zip")

    st.markdown('<div class="cs-section-header">Delete Session Entry</div>', unsafe_allow_html=True)
    if st.button("Delete this session inspection", key="delete_session_entry"):
        store.delete_inspection(chosen_id)
        st.session_state.pop("visual_report_pdf_bytes", None)
        st.session_state.pop("inspection_zip_bytes", None)
        st.success("Session inspection reference removed.")

    saved_pdfs = sorted(REPORT_OUTPUT_DIR.glob("*.pdf"), key=lambda path: path.stat().st_mtime, reverse=True) if REPORT_OUTPUT_DIR.is_dir() else []
    if saved_pdfs:
        names = [path.name for path in saved_pdfs]
        current = st.session_state.get("visual_report_selected_pdf")
        default_index = names.index(current) if current in names else 0
        selected_pdf_name = st.selectbox("Open saved PDF report", names, index=default_index, key="saved_visual_report_pdf")
        selected_pdf = REPORT_OUTPUT_DIR / selected_pdf_name
        pdf_bytes = selected_pdf.read_bytes()
        st.download_button(
            "Download selected PDF",
            data=pdf_bytes,
            file_name=selected_pdf.name,
            mime="application/pdf",
            width="stretch",
        )
        pdf_viewer = getattr(st, "pdf", None)
        if callable(pdf_viewer):
            try:
                pdf_viewer(pdf_bytes)
            except Exception:
                st.info("The built-in PDF preview is unavailable in this environment; use Download selected PDF.")
        else:
            try:
                import streamlit.components.v1 as components

                encoded = base64.b64encode(pdf_bytes).decode("ascii")
                components.html(
                    f'<iframe src="data:application/pdf;base64,{encoded}" width="100%" height="850" type="application/pdf"></iframe>',
                    height=870,
                    scrolling=True,
                )
            except Exception:
                st.info("PDF preview is unavailable in this browser; use Download selected PDF.")

        c1, c2, c3 = st.columns(3)
        c1.download_button("Download Markdown", md_report.encode("utf-8"), f"{chosen_id}.md", "text/markdown")
        c2.download_button("Download HTML", render_report_html(payload).encode("utf-8"), f"{chosen_id}.html", "text/html")
        c3.download_button("Download metadata JSON", json.dumps(payload, indent=2).encode("utf-8"), f"{chosen_id}.json", "application/json")