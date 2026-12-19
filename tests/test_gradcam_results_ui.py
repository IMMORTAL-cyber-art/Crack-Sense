"""Tests for the classifier Grad-CAM results panel.

Covers:
- real Grad-CAM generation and the three required visualizations;
- full-resolution display with aspect-ratio preservation for working copies;
- graceful failure without a heatmap;
- optional Grad-CAM failure while classification still succeeds;
- the actual Streamlit classification page after an upload + run.
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    import torchvision  # noqa: F401

    HAS_TORCHVISION = True
except Exception:
    HAS_TORCHVISION = False

try:
    from streamlit.testing.v1 import AppTest

    HAS_APPTEST = True
except Exception:
    HAS_APPTEST = False

try:
    from webapp.sections.gradcam_results import (  # noqa: E402
        GRADCAM_HEADING,
        prepare_gradcam_views,
        render_gradcam_results,
    )
    from webapp.utils import run_classification_and_gradcam  # noqa: E402

    HAS_APP_DEPS = True
except Exception:
    HAS_APP_DEPS = False

SAMPLES = PROJECT_ROOT / "assets" / "samples"
CRACKED = SAMPLES / "sdnet_wall_cracked_01.jpg"
UNCRACKED = SAMPLES / "sdnet_deck_uncracked_01.jpg"


def _resnet_available() -> bool:
    try:
        from src.classification.inference import get_checkpoint_source_status

        return get_checkpoint_source_status("ResNet-50")["available_locally"]
    except Exception:
        return False


def _gradient_image(width: int, height: int, seed: int = 0) -> Image.Image:
    """Deterministic non-constant RGB image with a smooth spatial gradient."""
    import numpy as np

    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    yy = np.broadcast_to(y, (height, width))
    xx = np.broadcast_to(x, (height, width))
    base = np.stack(
        [
            40 + 180 * xx,
            60 + 120 * yy,
            180 - 120 * xx,
        ],
        axis=-1,
    )
    noise = rng.normal(0, 4, size=(height, width, 3))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _write_harness(path: Path, image_path: Path, model: str, fail_gradcam: bool = False) -> None:
    harness = f"""
import sys
sys.path.insert(0, r"{PROJECT_ROOT}")
from PIL import Image
from webapp.sections.gradcam_results import render_gradcam_results
from webapp.utils import run_classification_and_gradcam

image = Image.open(r"{image_path}").convert("RGB")
payload = run_classification_and_gradcam(image, model_name={model!r}, require_gradcam=False)
"""
    if fail_gradcam:
        harness += """
payload["gradcam_result"] = None
payload["gradcam_error"] = "RuntimeError: simulated Grad-CAM failure"
"""
    harness += f'render_gradcam_results(payload, image, image, "{model}")\n'
    path.write_text(harness, encoding="utf-8")


@unittest.skipUnless(
    HAS_TORCH and HAS_TORCHVISION and HAS_APP_DEPS,
    "torch/torchvision/app deps required for Grad-CAM",
)
class TestPrepareGradCamViews(unittest.TestCase):
    def test_working_copy_is_upscaled_to_full_display(self):
        display = _gradient_image(320, 240)
        analysis = display.resize((160, 120), Image.Resampling.LANCZOS)
        heatmap = _gradient_image(20, 15, seed=1)
        overlay = _gradient_image(20, 15, seed=2)

        prepared_heatmap, live_overlay, analysis_rgb, display_rgb, upscaled = prepare_gradcam_views(
            heatmap, overlay, analysis, display, 45
        )

        self.assertTrue(upscaled)
        self.assertEqual(prepared_heatmap.size, display.size)
        self.assertEqual(live_overlay.size, display.size)
        self.assertEqual(analysis_rgb.size, analysis.size)
        self.assertEqual(display_rgb.size, display.size)
        self.assertNotEqual(
            live_overlay.getpixel((0, 0)),
            display_rgb.getpixel((0, 0)),
            "overlay should differ from the original when the heatmap is active",
        )

    def test_matching_sizes_do_not_resize(self):
        image = _gradient_image(128, 96)
        heatmap = _gradient_image(128, 96, seed=3)
        overlay = _gradient_image(128, 96, seed=4)

        prepared_heatmap, live_overlay, _, _, upscaled = prepare_gradcam_views(
            heatmap, overlay, image, image, 100
        )

        self.assertFalse(upscaled)
        self.assertEqual(prepared_heatmap.size, image.size)
        self.assertEqual(live_overlay.size, image.size)

    def test_constant_heatmap_is_rejected(self):
        image = _gradient_image(64, 48)
        blank = Image.new("RGB", (64, 48), (0, 0, 0))

        with self.assertRaises(ValueError):
            prepare_gradcam_views(blank, blank, image, image, 45)

    def test_mismatched_overlay_is_aligned_to_display(self):
        display = _gradient_image(200, 150)
        analysis = display.resize((100, 75), Image.Resampling.LANCZOS)
        heatmap = _gradient_image(24, 18, seed=5)
        overlay = _gradient_image(31, 23, seed=6)  # intentionally different size

        prepared_heatmap, live_overlay, _, _, _ = prepare_gradcam_views(
            heatmap, overlay, analysis, display, 0
        )

        self.assertEqual(prepared_heatmap.size, display.size)
        self.assertEqual(live_overlay.size, display.size)
        # 0% opacity means the overlay is the original image.
        self.assertEqual(live_overlay.tobytes(), display.tobytes())


@unittest.skipUnless(
    HAS_TORCH and HAS_TORCHVISION and HAS_APP_DEPS and _resnet_available(),
    "torch/torchvision/checkpoints required for Grad-CAM payload tests",
)
class TestGradCamPayloadAndFailures(unittest.TestCase):
    def test_real_payload_has_normalized_cam_and_three_views(self):
        image = Image.open(CRACKED).convert("RGB")
        payload = run_classification_and_gradcam(image, model_name="ResNet-50", require_gradcam=False)

        self.assertIsNone(payload["gradcam_error"])
        gradcam = payload["gradcam_result"]
        self.assertIsNotNone(gradcam)
        self.assertEqual(gradcam["heatmap_image"].size, image.size)
        self.assertEqual(gradcam["overlay_image"].size, image.size)
        self.assertEqual(gradcam["cam_normalized"].shape, (image.height, image.width))
        self.assertGreaterEqual(float(gradcam["cam_normalized"].min()), 0.0)
        self.assertLessEqual(float(gradcam["cam_normalized"].max()), 1.0)
        self.assertGreater(float(gradcam["cam_normalized"].std()), 0.0)

        views = _run_component_harness(image, "ResNet-50", fail_gradcam=False)
        self.assertEqual(len(views["images"]), 3)
        self.assertTrue(any("Grad-CAM Heatmap" in caption for caption in views["captions"]))
        self.assertTrue(any("Grad-CAM Overlay" in caption for caption in views["captions"]))
        self.assertTrue(any("Original Image" in caption for caption in views["captions"]))

    def test_uncracked_image_also_produces_valid_gradcam(self):
        image = Image.open(UNCRACKED).convert("RGB")
        payload = run_classification_and_gradcam(image, model_name="ResNet-50", require_gradcam=False)
        self.assertIsNone(payload["gradcam_error"])
        self.assertEqual(payload["gradcam_result"]["heatmap_image"].size, image.size)
        views = _run_component_harness(image, "ResNet-50", fail_gradcam=False)
        self.assertEqual(len(views["images"]), 3)

    def test_optional_gradcam_failure_still_returns_classification(self):
        image = Image.open(CRACKED).convert("RGB")
        from unittest import mock

        with mock.patch(
            "webapp.utils.generate_gradcam",
            side_effect=RuntimeError("simulated missing gradients"),
        ):
            payload = run_classification_and_gradcam(image, model_name="ResNet-50", require_gradcam=False)
            self.assertIsNotNone(payload["prediction_result"])
            self.assertIsNone(payload["gradcam_result"])
            self.assertIn("simulated missing gradients", payload["gradcam_error"])
            self.assertIn(payload["prediction_result"]["predicted_class"], ("Cracked", "Non-cracked"))
            self.assertTrue(0.0 <= payload["prediction_result"]["confidence"] <= 100.0)

            with self.assertRaises(RuntimeError):
                run_classification_and_gradcam(image, model_name="ResNet-50", require_gradcam=True)

    def test_component_shows_error_and_no_heatmap_when_gradcam_fails(self):
        image = Image.open(CRACKED).convert("RGB")
        views = _run_component_harness(image, "ResNet-50", fail_gradcam=True)
        self.assertEqual(len(views["images"]), 0)
        self.assertTrue(any("could not be generated" in message.lower() for message in views["errors"]))
        self.assertFalse(any("Grad-CAM Heatmap" in caption for caption in views["captions"]))


def _run_component_harness(image: Image.Image, model: str, fail_gradcam: bool) -> dict:
    if not HAS_APPTEST:
        raise unittest.SkipTest("streamlit.testing.v1 unavailable")

    with tempfile.TemporaryDirectory() as tmpdir:
        source = Path(tmpdir) / "input.png"
        image.save(source, format="PNG")
        harness = Path(tmpdir) / "harness.py"
        _write_harness(harness, source, model, fail_gradcam=fail_gradcam)
        app = AppTest.from_file(str(harness), default_timeout=120).run()
        errors = [str(exc) for exc in app.exception]
        if errors:
            raise AssertionError(f"Streamlit harness raised: {errors}")
        return {
            "images": list(app.image),
            "captions": [caption for item in app.image for caption in item.captions],
            "markdown": [item.value for item in app.markdown],
            "errors": [item.value for item in app.error],
        }


@unittest.skipUnless(
    HAS_TORCH and HAS_TORCHVISION and HAS_APPTEST and HAS_APP_DEPS and _resnet_available(),
    "Streamlit AppTest/torch/checkpoints required",
)
class TestStreamlitClassificationPage(unittest.TestCase):
    def _exercise_full_page(
        self,
        image: Image.Image,
        model: str,
        image_bytes: bytes,
        filename: str | None = None,
        mime: str = "image/jpeg",
        mock_target: str | None = None,
        mock_side_effect: Exception | str | None = None,
    ) -> object:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(PROJECT_ROOT / "webapp" / "app.py"), default_timeout=180).run()
        self.assertEqual(list(app.exception), [])

        nav_button = next(b for b in app.button if b.key == "cs_nav_Image Upload and Inspection")
        nav_button.click()
        app.run()
        self.assertEqual(list(app.exception), [])

        uploader = next(u for u in app.file_uploader if u.key == "upload_file_widget")
        uploader.set_value((filename or image.filename, image_bytes, mime))
        app.run()
        self.assertEqual(list(app.exception), [])

        patcher = contextlib.nullcontext()
        if mock_target is not None:
            patcher = mock.patch(mock_target, side_effect=mock_side_effect)

        with patcher:
            model_select = next(s for s in app.selectbox if s.key == "cls_ref_model")
            model_select.set_value(model)
            app.run()
            self.assertEqual(list(app.exception), [])

            run_button = next(b for b in app.button if b.label == f"Run {model} + Grad-CAM")
            run_button.click()
            app.run()
            self.assertEqual(list(app.exception), [])
        return app

    def _assert_three_views(self, app: object, expected_class: str) -> None:
        markdowns = [item.value for item in app.markdown]
        self.assertTrue(any(GRADCAM_HEADING in value for value in markdowns))
        captions = [caption for item in app.image for caption in item.captions]
        self.assertTrue(any("Original Image" in caption for caption in captions))
        self.assertTrue(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertTrue(any("Grad-CAM Overlay" in caption for caption in captions))
        self.assertGreaterEqual(len(app.image), 4)

        text = "\n".join(markdowns)
        self.assertIn("Predicted class", text)
        self.assertIn("Confidence", text)
        self.assertIn(expected_class, text)

    def test_upload_run_with_cracked_image_and_resnet50(self):
        if not (CRACKED.is_file() and UNCRACKED.is_file()):
            self.skipTest("sample images unavailable")
        image = Image.open(CRACKED).convert("RGB")
        image.filename = CRACKED.name
        app = self._exercise_full_page(image, "ResNet-50", CRACKED.read_bytes())
        self._assert_three_views(app, "Cracked")

    def test_upload_run_with_uncracked_image_and_mobilenetv2(self):
        if not (CRACKED.is_file() and UNCRACKED.is_file()):
            self.skipTest("sample images unavailable")
        image = Image.open(UNCRACKED).convert("RGB")
        image.filename = UNCRACKED.name
        app = self._exercise_full_page(image, "MobileNetV2", UNCRACKED.read_bytes())
        self._assert_three_views(app, "Non-cracked")

    def test_large_upload_preserves_original_dimensions(self):
        if not CRACKED.is_file():
            self.skipTest("sample images unavailable")
        rng = np.random.default_rng(11)
        array = rng.integers(120, 200, size=(1600, 2400, 3), dtype=np.uint8)
        array[700:720, 300:2100] = (35, 35, 35)  # simulated crack
        image = Image.fromarray(array, mode="RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        app = self._exercise_full_page(
            image,
            "ResNet-50",
            buffer.getvalue(),
            filename="large_concrete_test.png",
            mime="image/png",
        )
        captions = [caption for item in app.image for caption in item.captions]
        self.assertTrue(any("Original Image (2400×1600 px)" in caption for caption in captions))
        self.assertTrue(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertTrue(any("Grad-CAM Overlay" in caption for caption in captions))
        self.assertTrue(
            any("bounded working copy and upscaled" in caption.value for caption in app.caption)
        )

    def test_full_page_hides_heatmap_when_gradcam_fails(self):
        if not CRACKED.is_file():
            self.skipTest("sample images unavailable")
        image = Image.open(CRACKED).convert("RGB")
        image.filename = CRACKED.name

        with mock.patch(
            "webapp.utils.generate_gradcam",
            side_effect=RuntimeError("simulated missing gradients"),
        ):
            app = self._exercise_full_page(image, "ResNet-50", CRACKED.read_bytes())

        captions = [caption for item in app.image for caption in item.captions]
        self.assertFalse(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertFalse(any("Grad-CAM Overlay" in caption for caption in captions))
        errors = [item.value for item in app.error]
        self.assertTrue(any("could not be generated" in error.lower() for error in errors))

    def test_full_page_handles_classification_failure_without_exception(self):
        if not CRACKED.is_file():
            self.skipTest("sample images unavailable")
        image = Image.open(CRACKED).convert("RGB")
        image.filename = CRACKED.name

        app = self._exercise_full_page(
            image,
            "ResNet-50",
            CRACKED.read_bytes(),
            mock_target="webapp.utils.predict_image",
            mock_side_effect=RuntimeError("simulated classifier failure"),
        )

        self.assertEqual(list(app.exception), [])
        self.assertTrue(
            any("classification failed" in error.value.lower() for error in app.error)
        )
        captions = [caption for item in app.image for caption in item.captions]
        self.assertFalse(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertFalse(any("Grad-CAM Overlay" in caption for caption in captions))

    def test_full_page_replaces_successful_heatmap_with_error(self):
        if not CRACKED.is_file():
            self.skipTest("sample images unavailable")
        image = Image.open(CRACKED).convert("RGB")
        image.filename = CRACKED.name

        app = self._exercise_full_page(image, "ResNet-50", CRACKED.read_bytes())
        self._assert_three_views(app, "Cracked")

        with mock.patch(
            "webapp.utils.generate_gradcam",
            side_effect=RuntimeError("simulated missing gradients"),
        ):
            run_button = next(b for b in app.button if b.label == "Run ResNet-50 + Grad-CAM")
            run_button.click()
            app.run()

        self.assertEqual(list(app.exception), [])
        captions = [caption for item in app.image for caption in item.captions]
        self.assertFalse(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertTrue(
            any("could not be generated" in error.value.lower() for error in app.error)
        )


@unittest.skipUnless(
    HAS_TORCH and HAS_TORCHVISION and HAS_APPTEST and HAS_APP_DEPS and _resnet_available(),
    "Streamlit AppTest/torch/checkpoints required",
)
class TestGradCamNavigation(unittest.TestCase):
    """Tests for Grad-CAM persistence across navigation between Upload and Segmentation."""

    def _navigate_to_upload(self, app: object) -> None:
        nav_btn = next(b for b in app.button if b.key == "cs_nav_Image Upload and Inspection")
        nav_btn.click()
        app.run()
        self.assertEqual(list(app.exception), [])

    def _upload_image(self, app: object, image_path: Path) -> None:
        uploader = next(u for u in app.file_uploader if u.key == "upload_file_widget")
        uploader.set_value((image_path.name, image_path.read_bytes(), "image/jpeg"))
        app.run()
        self.assertEqual(list(app.exception), [])

    def _run_gradcam(self, app: object, model: str = "ResNet-50") -> None:
        model_select = next(s for s in app.selectbox if s.key == "cls_ref_model")
        model_select.set_value(model)
        app.run()
        self.assertEqual(list(app.exception), [])
        run_btn = next(b for b in app.button if b.label == f"Run {model} + Grad-CAM")
        run_btn.click()
        app.run()
        self.assertEqual(list(app.exception), [])

    def _navigate_to_segmentation(self, app: object) -> None:
        seg_btn = next(b for b in app.button if b.key == "cs_nav_Crack Segmentation")
        seg_btn.click()
        app.run()
        self.assertEqual(list(app.exception), [])

    def _assert_gradcam_on_segmentation(self, app: object) -> None:
        captions = [cap for item in app.image for cap in item.captions]
        self.assertTrue(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertTrue(any("Grad-CAM Overlay" in caption for caption in captions))
        self.assertTrue(any("Original Image" in caption for caption in captions))
        errors = [str(e) for e in app.error]
        self.assertEqual([], errors)

    def _assert_no_gradcam_on_segmentation(self, app: object) -> None:
        captions = [cap for item in app.image for cap in item.captions]
        self.assertFalse(any("Grad-CAM Heatmap" in caption for caption in captions))
        self.assertFalse(any("Grad-CAM Overlay" in caption for caption in captions))
        info_messages = [i.value for i in app.info]
        self.assertTrue(
            any("No Grad-CAM attribution available" in msg for msg in info_messages),
            f"Expected instruction message, got info messages: {info_messages}",
        )

    def test_gradcam_persists_on_segmentation_after_upload(self):
        if not CRACKED.is_file():
            self.skipTest("sample images unavailable")

        app = AppTest.from_file(str(PROJECT_ROOT / "webapp" / "app.py"), default_timeout=300).run()
        self._navigate_to_upload(app)
        self._upload_image(app, CRACKED)
        self._run_gradcam(app, "ResNet-50")

        # Verify Grad-CAM is shown on Upload page before navigation
        captions = [cap for item in app.image for cap in item.captions]
        self.assertTrue(any("Grad-CAM Heatmap" in caption for caption in captions))

        # Navigate to Segmentation: Grad-CAM should still be accessible
        self._navigate_to_segmentation(app)
        self._assert_gradcam_on_segmentation(app)

    def test_segmentation_shows_instruction_when_no_gradcam(self):
        if not CRACKED.is_file():
            self.skipTest("sample images unavailable")

        app = AppTest.from_file(str(PROJECT_ROOT / "webapp" / "app.py"), default_timeout=300).run()
        self._navigate_to_upload(app)
        self._upload_image(app, CRACKED)
        # Do NOT run Grad-CAM

        self._navigate_to_segmentation(app)
        self._assert_no_gradcam_on_segmentation(app)

    def test_stale_gradcam_cleared_when_different_image_uploaded(self):
        if not CRACKED.is_file() or not UNCRACKED.is_file():
            self.skipTest("sample images unavailable")

        app = AppTest.from_file(str(PROJECT_ROOT / "webapp" / "app.py"), default_timeout=300).run()
        self._navigate_to_upload(app)
        self._upload_image(app, CRACKED)
        self._run_gradcam(app, "ResNet-50")

        # Upload a different image: stale Grad-CAM for the first image should be cleared
        self._upload_image(app, UNCRACKED)
        app.run()
        self.assertEqual(list(app.exception), [])

        # Navigate to Segmentation: no Grad-CAM for the new image yet
        self._navigate_to_segmentation(app)
        self._assert_no_gradcam_on_segmentation(app)


if __name__ == "__main__":
    unittest.main()
