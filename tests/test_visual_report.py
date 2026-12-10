from __future__ import annotations

from io import BytesIO
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader

from src.inspection.visual_report import (
    CONTENT_WIDTH,
    MARGIN,
    _image_card,
    _measurement_rows,
    render_visual_inspection_pdf,
)
from src.monitoring.store import MonitoringStore
from src.segmentation.measurements import quantify_crack_mask


class VisualInspectionReportTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (96, 72), (145, 150, 152))
        self.mask = np.zeros((72, 96), dtype=np.uint8)
        self.mask[24:31, 18:72] = 1
        self.measurements = quantify_crack_mask(self.mask)
        self.record = {
            "inspection_id": "TEST-001",
            "inspection_date": "2026-12-10",
            "structure_id": "Test structure",
            "inspection_location": "Test component",
            "original_filename": "inspection.png",
            "model_version": "CrackUNet-v2-384",
            "model_checkpoint": "unet_fresh_concrete_v2_384_best.pth",
            "input_resolution": [384, 384],
            "probability_threshold": 0.5,
            **self.measurements,
        }
        self.structure = {"name": "Test structure", "structure_type": "Concrete beam"}

    @staticmethod
    def _read_pdf(pdf_bytes):
        return PdfReader(BytesIO(pdf_bytes))

    def _assert_six_pages(self, pdf_bytes):
        reader = self._read_pdf(pdf_bytes)
        self.assertEqual(len(reader.pages), 6)
        for page in reader.pages:
            self.assertEqual(len(page.images), 1)
            self.assertEqual(page.images[0].image.size, (1240, 1754))

    def test_in_memory_generation_without_archived_inspection(self):
        evidence = {
            "original_image": self.image,
            "overlay": self.image,
            "binary_mask": self.mask,
            "probability_visualization": self.image,
        }

        pdf_bytes = render_visual_inspection_pdf(self.record, self.structure, evidence)

        self._assert_six_pages(pdf_bytes)

    def test_archived_inspection_generation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = MonitoringStore(temp_dir)
            store.register_structure("test", "Test structure", "Test component", "Concrete beam")
            record = store.add_inspection(
                structure_id="test",
                inspection_location="Test component",
                inspection_date="2026-12-10",
                original_image=self.image,
                binary_mask=self.mask,
                measurements=self.measurements,
                model_version="CrackUNet-v2-384",
                extra_metadata={"original_filename": "inspection.png"},
                segmentation_result={
                    "model_version": "CrackUNet-v2-384",
                    "checkpoint_path": "unet_fresh_concrete_v2_384_best.pth",
                    "input_size": [384, 384],
                    "threshold": 0.5,
                    "overlay_image": self.image,
                    "confidence_image": self.image,
                },
            )
            evidence = store.load_inspection_report_assets(record)
            structure = store.list_structures()[0]

            pdf_bytes = render_visual_inspection_pdf(record, structure, evidence)

        self._assert_six_pages(pdf_bytes)

    def test_missing_original_gradcam_skeleton_and_width_are_supported(self):
        evidence = {
            "original_image": None,
            "gradcam": None,
            "skeleton_visualization": None,
            "width_visualization": None,
        }

        pdf_bytes = render_visual_inspection_pdf(self.record, self.structure, evidence)

        self._assert_six_pages(pdf_bytes)

    def test_missing_visual_fallbacks_are_content_sized(self):
        page = Image.new("RGB", (1240, 1754), "white")
        draw = ImageDraw.Draw(page)
        skeleton_height = _image_card(
            page, draw, MARGIN, 210, CONTENT_WIDTH // 2, "Crack skeleton", None,
            "Mask-derived medial trace used by the pixel-length calculation.",
        )
        width_height = _image_card(
            page, draw, MARGIN, 210, CONTENT_WIDTH // 2, "Local width visualization", None,
            "Mask-derived pixel widths; physical scale is not implied.",
        )
        self.assertLess(skeleton_height, 180)
        self.assertLess(width_height, 180)

    def test_report_measurement_values_match_saved_record(self):
        rows = _measurement_rows(self.record, 10)
        values = {row[0]: row[1] for row in rows}

        self.assertEqual(values["Crack area"], f"{self.measurements['crack_pixel_area']:,} px^2")
        self.assertEqual(values["Crack area ratio"], f"{self.measurements['crack_area_ratio_percent']:,.4f}%")
        self.assertEqual(values["Crack length"], f"{self.measurements['crack_length_px']:,.2f} px")
        self.assertEqual(values["Average crack width"], f"{self.measurements['avg_crack_width_px']:,.2f} px")
        self.assertEqual(values["Maximum crack width"], f"{self.measurements['max_crack_width_px']:,.2f} px")
        self.assertEqual(values["Connected crack components"], str(self.measurements["crack_count"]))
        self.assertIn("8-connected", rows[2][2])
        self.assertIn("configured 10-pixel minimum", rows[5][2])


if __name__ == "__main__":
    unittest.main()