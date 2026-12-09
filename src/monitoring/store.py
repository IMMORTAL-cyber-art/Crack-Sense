"""
Persistent JSON + file storage for Crack Monitoring structures and timestamped inspections.
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image

from src.config import load_settings, resolve_project_path
from src.inspection.visuals import build_mask_visual_evidence


def _sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip())
    if not cleaned:
        raise ValueError("Structure ID cannot be empty.")
    return cleaned


class MonitoringStore:
    """File-backed store for concrete structures, inspection images, masks, and measurements."""

    def __init__(self, base_dir: str | Path | None = None):
        if base_dir is None:
            cfg = load_settings()
            self.base_dir = resolve_project_path(cfg["paths"]["monitoring_dir"])
        else:
            self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "monitoring_db.json"
        if not self.db_path.is_file():
            self._write_db({"structures": {}, "inspections": [], "maintenance_log": []})

    def _read_db(self) -> dict[str, Any]:
        with open(self.db_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_db(self, data: dict[str, Any]) -> None:
        tmp = self.db_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        tmp.replace(self.db_path)

    def register_structure(
        self,
        structure_id: str,
        name: str,
        inspection_location: str,
        structure_type: str = "Concrete Surface",
        notes: str = "",
    ) -> dict[str, Any]:
        """Register or update a concrete structure / inspection location."""
        sid = _sanitize_id(structure_id)
        db = self._read_db()
        existing = db["structures"].get(sid)
        record = {
            "structure_id": sid,
            "name": name.strip() or sid,
            "inspection_location": inspection_location.strip(),
            "structure_type": structure_type.strip(),
            "notes": notes.strip(),
            "created_at": existing["created_at"] if existing else datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        db["structures"][sid] = record
        self._write_db(db)
        return record

    def list_structures(self) -> list[dict[str, Any]]:
        db = self._read_db()
        return sorted(db.get("structures", {}).values(), key=lambda x: x["structure_id"])

    def add_inspection(
        self,
        structure_id: str,
        inspection_location: str,
        inspection_date: str,
        original_image: Image.Image,
        binary_mask: np.ndarray | None,
        measurements: dict[str, Any],
        model_version: str,
        modality: str = "Smartphone Photograph",
        lighting_condition: str = "Normal Daylight",
        inspection_notes: str = "",
        extra_metadata: dict[str, Any] | None = None,
        segmentation_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save an inspection image, mask, measurements, and metadata."""
        sid = _sanitize_id(structure_id)
        db = self._read_db()
        if sid not in db["structures"]:
            db["structures"][sid] = {
                "structure_id": sid,
                "name": sid,
                "inspection_location": inspection_location.strip(),
                "structure_type": "Concrete Surface",
                "notes": "",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }

        insp_id = f"INSP-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        insp_dir = self.base_dir / sid / insp_id
        insp_dir.mkdir(parents=True, exist_ok=True)

        orig_path = insp_dir / "original.png"
        original_image.convert("RGB").save(orig_path, format="PNG")

        mask_path_str: str | None = None
        if binary_mask is not None:
            mask_path = insp_dir / "mask.png"
            mask_u8 = ((binary_mask > 0).astype(np.uint8) * 255)
            cv2.imwrite(str(mask_path), mask_u8)
            mask_path_str = str(mask_path.relative_to(self.base_dir))

        evidence_paths: dict[str, str | None] = {
            "overlay_path": None,
            "probability_visualization_path": None,
            "probability_map_path": None,
            "skeleton_visualization_path": None,
            "width_visualization_path": None,
        }
        if segmentation_result:
            saved_images = {
                "overlay_path": ("overlay.png", segmentation_result.get("overlay_image")),
                "probability_visualization_path": ("probability_visualization.png", segmentation_result.get("confidence_image")),
            }
            for field, (filename, image) in saved_images.items():
                if isinstance(image, Image.Image):
                    image.save(insp_dir / filename, format="PNG")
                    evidence_paths[field] = str((insp_dir / filename).relative_to(self.base_dir))
            probability_map = segmentation_result.get("probability_map")
            if probability_map is not None:
                probability_path = insp_dir / "probability_map.npy"
                np.save(probability_path, np.asarray(probability_map, dtype=np.float32), allow_pickle=False)
                evidence_paths["probability_map_path"] = str(probability_path.relative_to(self.base_dir))

        if binary_mask is not None:
            derived = build_mask_visual_evidence(binary_mask)
            for field, filename in (
                ("skeleton_visualization_path", "skeleton.png"),
                ("width_visualization_path", "width_visualization.png"),
            ):
                derived["skeleton" if field == "skeleton_visualization_path" else "width_visualization"].save(
                    insp_dir / filename, format="PNG"
                )
                evidence_paths[field] = str((insp_dir / filename).relative_to(self.base_dir))

        seg_meta = segmentation_result or {}
        transform_info = seg_meta.get("transform_info") or {}
        input_size = seg_meta.get("input_size")
        if input_size is None and transform_info.get("target_height") and transform_info.get("target_width"):
            input_size = [transform_info["target_height"], transform_info["target_width"]]
        meta = extra_metadata or {}
        mm_per_pixel = measurements.get("mm_per_pixel")
        calibrated = bool(
            measurements.get("calibrated")
            and isinstance(mm_per_pixel, (int, float))
            and math.isfinite(float(mm_per_pixel))
            and float(mm_per_pixel) > 0
        )

        record = {
            "inspection_id": insp_id,
            "structure_id": sid,
            "inspection_location": inspection_location.strip(),
            "inspection_date": inspection_date,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
            "original_image_path": str(orig_path.relative_to(self.base_dir)),
            "mask_path": mask_path_str,
            "model_version": model_version,
            "model_role": seg_meta.get("model_role"),
            "model_checkpoint": Path(seg_meta["checkpoint_path"]).name if seg_meta.get("checkpoint_path") else None,
            "input_resolution": list(input_size) if isinstance(input_size, (tuple, list)) else None,
            "probability_threshold": seg_meta.get("threshold"),
            "inference_ms": seg_meta.get("inference_ms"),
            "segmentation_evidence": evidence_paths,
            "original_filename": meta.get("original_filename"),
            "original_format": meta.get("original_format"),
            "original_width": meta.get("original_width", original_image.width),
            "original_height": meta.get("original_height", original_image.height),
            "modality": modality,
            "lighting_condition": lighting_condition,
            "inspection_notes": inspection_notes.strip(),
            "crack_detected": measurements.get("crack_detected"),
            "calibrated": calibrated,
            "mm_per_pixel": float(mm_per_pixel) if calibrated else None,
            "calibration": measurements.get("calibration", {}),
            "crack_pixel_area": measurements.get("crack_pixel_area"),
            "crack_area_ratio_percent": measurements.get("crack_area_ratio_percent"),
            "crack_length_px": measurements.get("crack_length_px"),
            "avg_crack_width_px": measurements.get("avg_crack_width_px"),
            "max_crack_width_px": measurements.get("max_crack_width_px"),
            "crack_count": measurements.get("crack_count"),
            "crack_density_px_per_px2": measurements.get("crack_density_px_per_px2"),
            "crack_area_mm2": measurements.get("crack_area_mm2") if calibrated else None,
            "crack_length_mm": measurements.get("crack_length_mm") if calibrated else None,
            "avg_crack_width_mm": measurements.get("avg_crack_width_mm") if calibrated else None,
            "max_crack_width_mm": measurements.get("max_crack_width_mm") if calibrated else None,
            "crack_density_m_per_m2": measurements.get("crack_density_m_per_m2") if calibrated else None,
            "crack_depth_available": False,
            "crack_depth_mm": None,
            "extra_metadata": extra_metadata or {},
        }
        db["inspections"].append(record)
        db["structures"][sid]["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self._write_db(db)
        return record

    def delete_inspection(self, inspection_id: str) -> bool:
        """Delete an inspection record and its stored files."""
        db = self._read_db()
        before = len(db.get("inspections", []))
        db["inspections"] = [r for r in db.get("inspections", []) if r.get("inspection_id") != inspection_id]
        if len(db["inspections"]) == before:
            return False
        self._write_db(db)
        import shutil
        if self.base_dir.is_dir():
            for sid_dir in self.base_dir.iterdir():
                target = sid_dir / inspection_id
                if target.is_dir():
                    try:
                        shutil.rmtree(target)
                    except Exception:
                        pass
        return True

    def list_inspections(
        self,
        structure_id: str | None = None,
        location_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return inspections sorted chronologically by `inspection_date`."""
        db = self._read_db()
        rows = db.get("inspections", [])
        if structure_id:
            sid = _sanitize_id(structure_id)
            rows = [r for r in rows if r["structure_id"] == sid]
        if location_filter:
            needle = location_filter.strip().lower()
            rows = [r for r in rows if needle in r.get("inspection_location", "").lower()]
        return sorted(rows, key=lambda r: (r.get("inspection_date", ""), r.get("recorded_at", "")))

    def load_inspection_assets(self, record: dict[str, Any]) -> tuple[Image.Image | None, np.ndarray | None]:
        """Load preserved original image and binary mask for a stored inspection record."""
        orig_rel = record.get("original_image_path")
        mask_rel = record.get("mask_path")
        orig_img = None
        mask_arr = None
        if orig_rel:
            p = self.base_dir / orig_rel
            if p.is_file():
                with Image.open(p) as im:
                    orig_img = im.convert("RGB")
        if mask_rel:
            mp = self.base_dir / mask_rel
            if mp.is_file():
                raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    mask_arr = (raw > 0).astype(np.uint8)
        return orig_img, mask_arr

    def load_inspection_report_assets(self, record: dict[str, Any]) -> dict[str, Any]:
        """Load only archived inspection evidence; never recompute a prediction."""
        from io import BytesIO

        root = self.base_dir.resolve()

        def resolve(relative_path: str | None) -> Path | None:
            if not relative_path:
                return None
            candidate = (self.base_dir / relative_path).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                return None
            return candidate if candidate.is_file() else None

        original, mask = self.load_inspection_assets(record)
        paths = record.get("segmentation_evidence") or {}
        images: dict[str, Image.Image | None] = {}
        for key in ("overlay_path", "probability_visualization_path", "skeleton_visualization_path", "width_visualization_path"):
            path = resolve(paths.get(key))
            if path is None:
                images[key.removesuffix("_path")] = None
                continue
            try:
                with Image.open(path) as im:
                    images[key.removesuffix("_path")] = im.convert("RGB")
            except (OSError, ValueError):
                images[key.removesuffix("_path")] = None

        probability_path = resolve(paths.get("probability_map_path"))
        probability_map = None
        if probability_path is not None:
            try:
                probability_map = np.load(BytesIO(probability_path.read_bytes()), allow_pickle=False)
            except (OSError, ValueError):
                probability_map = None
        return {
            "original_image": original,
            "binary_mask": mask,
            "probability_map": probability_map,
            **images,
        }

    def add_maintenance_entry(
        self,
        structure_id: str,
        action_taken: str,
        performed_by: str,
        date_str: str,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record a maintenance or follow-up action in the persistent maintenance log."""
        sid = _sanitize_id(structure_id)
        db = self._read_db()
        entry = {
            "entry_id": f"MNT-{uuid.uuid4().hex[:8].upper()}",
            "structure_id": sid,
            "date": date_str,
            "action_taken": action_taken.strip(),
            "performed_by": performed_by.strip(),
            "notes": notes.strip(),
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
        }
        db.setdefault("maintenance_log", []).append(entry)
        self._write_db(db)
        return entry

    def list_maintenance_log(self, structure_id: str | None = None) -> list[dict[str, Any]]:
        db = self._read_db()
        entries = db.get("maintenance_log", [])
        if structure_id:
            sid = _sanitize_id(structure_id)
            entries = [e for e in entries if e["structure_id"] == sid]
        return sorted(entries, key=lambda e: (e.get("date", ""), e.get("recorded_at", "")), reverse=True)
