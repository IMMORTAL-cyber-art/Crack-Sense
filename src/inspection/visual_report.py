"""Image-rich, multi-page PDF reports built from persisted inspection records."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


PAGE_SIZE = (1240, 1754)  # A4-like portrait page at print-friendly resolution.
NAVY = (19, 39, 66)
BLUE = (36, 104, 166)
PALE = (239, 244, 248)
INK = (34, 47, 62)
MUTED = (93, 108, 123)
WHITE = (255, 255, 255)
LINE = (207, 217, 226)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["arialbd.ttf" if bold else "arial.ttf", "segoeuib.ttf" if bold else "segoeui.ttf"]
    for name in names:
        path = Path("C:/Windows/Fonts") / name
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: Any, size: int = 25, color=INK, bold=False):
    draw.text(xy, str(value), font=_font(size, bold), fill=color)


def _wrap(draw: ImageDraw.ImageDraw, text: str, width: int, font: ImageFont.ImageFont) -> list[str]:
    words = str(text).split()
    rows: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), trial, font=font)[2] > width:
            rows.append(current)
            current = word
        else:
            current = trial
    if current:
        rows.append(current)
    return rows or [""]


def _new_page(section: str, inspection_id: str, page_num: int, total_pages: int = 3) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    page = Image.new("RGB", PAGE_SIZE, WHITE)
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, PAGE_SIZE[0], 112), fill=NAVY)
    _text(draw, (64, 27), "CRACK SENSE  /  STRUCTURAL CONCRETE INSPECTION", 27, WHITE, True)
    _text(draw, (64, 130), section, 38, NAVY, True)
    draw.line((64, 181, 1176, 181), fill=BLUE, width=4)
    draw.line((64, 1687, 1176, 1687), fill=LINE, width=2)
    _text(draw, (64, 1704), f"Inspection {inspection_id}  •  Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", 16, MUTED)
    _text(draw, (1055, 1704), f"Page {page_num} of {total_pages}", 16, MUTED)
    return page, draw


def _fit_image(image: Image.Image | None, size: tuple[int, int]) -> Image.Image | None:
    if image is None:
        return None
    im = image.convert("RGB")
    return ImageOps.contain(im, size, method=Image.Resampling.LANCZOS)


def _panel(page: Image.Image, draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, image: Image.Image | None, note: str = "") -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=14, fill=WHITE, outline=LINE, width=2)
    _text(draw, (x1 + 20, y1 + 15), title, 22, NAVY, True)
    ix1, iy1 = x1 + 18, y1 + 56
    iw, ih = x2 - x1 - 36, y2 - y1 - 106
    fitted = _fit_image(image, (iw, ih))
    if fitted is not None:
        px = ix1 + (iw - fitted.width) // 2
        py = iy1 + (ih - fitted.height) // 2
        draw.rectangle((ix1, iy1, ix1 + iw, iy1 + ih), fill=PALE)
        page.paste(fitted, (px, py))
    else:
        draw.rounded_rectangle((ix1, iy1, ix1 + iw, iy1 + ih), radius=8, fill=PALE)
        placeholder = "Evidence not saved for this inspection"
        font = _font(19)
        rows = _wrap(draw, placeholder, iw - 28, font)
        py = iy1 + ih // 2 - 12 * len(rows)
        for row in rows:
            draw.text((ix1 + 14, py), row, font=font, fill=MUTED)
            py += 28
    if note:
        _text(draw, (x1 + 20, y2 - 38), note, 16, MUTED)


def _info_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, rows: list[tuple[str, Any]]) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=14, fill=PALE, outline=LINE, width=2)
    _text(draw, (x1 + 22, y1 + 16), title, 23, NAVY, True)
    y = y1 + 60
    for label, value in rows:
        _text(draw, (x1 + 22, y), f"{label}:", 18, MUTED, True)
        font = _font(19)
        for line in _wrap(draw, str(value if value not in (None, "") else "Not recorded"), x2 - x1 - 245, font):
            draw.text((x1 + 245, y), line, font=font, fill=INK)
            y += 27
        y += 8
        if y > y2 - 22:
            break


def render_visual_inspection_pdf(
    record: dict[str, Any],
    structure: dict[str, Any] | None,
    evidence: dict[str, Any],
    sample_watermark: bool = False,
) -> bytes:
    """Render a compact three-page PDF using saved record data and artifacts only."""
    inspection_id = str(record.get("inspection_id") or "Inspection")
    structure = structure or {}
    original = evidence.get("original_image")
    mask = evidence.get("binary_mask")
    mask_image = evidence.get("binary_mask_image")
    if mask_image is None and mask is not None:
        import numpy as np

        mask_image = Image.fromarray((np.asarray(mask) > 0).astype("uint8") * 255, mode="L")
    calibrated = bool(record.get("calibrated")) and record.get("mm_per_pixel") is not None and float(record.get("mm_per_pixel") or 0) > 0

    # Page 1: cover and original inspection photograph.
    page1, d1 = _new_page("Surface Crack Inspection Report", inspection_id, 1)
    _text(d1, (66, 204), "VISUAL CONDITION RECORD", 19, BLUE, True)
    _text(d1, (66, 241), structure.get("name") or record.get("structure_id") or "Structure not recorded", 35, NAVY, True)
    _text(d1, (66, 291), f"{structure.get('structure_type') or 'Concrete surface'}  •  {record.get('inspection_location') or structure.get('inspection_location') or 'Location not recorded'}", 20, MUTED)
    _info_card(d1, (64, 335, 1176, 610), "Inspection information", [
        ("Inspection ID", inspection_id),
        ("Inspection date/time", record.get("inspection_date") or "Not recorded"),
        ("Project / structure", structure.get("name") or record.get("structure_id") or "Not recorded"),
        ("Component / location", record.get("inspection_location") or structure.get("inspection_location") or "Not recorded"),
        ("Original image file", record.get("original_filename") or "Not recorded"),
        ("Image dimensions", f"{original.width} × {original.height} px" if original else "Not available"),
    ])
    _panel(page1, d1, (64, 640, 1176, 1515), "Original concrete photograph", original, "Original saved inspection image; no prediction was regenerated.")
    d1.rounded_rectangle((64, 1540, 1176, 1648), radius=12, fill=(255, 248, 231), outline=(230, 197, 127), width=2)
    _text(d1, (86, 1558), "Review note", 20, NAVY, True)
    note = record.get("inspection_notes") or "No inspector notes were saved for this inspection."
    for idx, line in enumerate(_wrap(d1, note, 1045, _font(18))[:2]):
        _text(d1, (86, 1590 + idx * 25), line, 18, INK)

    # Page 2: stored AI and mask-derived evidence.
    page2, d2 = _new_page("Segmentation Evidence", inspection_id, 2)
    _panel(page2, d2, (64, 205, 610, 690), "Original photograph", original)
    _panel(page2, d2, (630, 205, 1176, 690), "Crack overlay", evidence.get("overlay"))
    mask_title = "Saved binary crack mask" if record.get("model_version") else "Saved binary mask"
    _panel(page2, d2, (64, 715, 610, 1160), mask_title, mask_image)
    _panel(page2, d2, (630, 715, 1176, 1160), "Crack probability visualization", evidence.get("probability_visualization"), "Uncalibrated model probability; not an uncertainty explanation.")
    _panel(page2, d2, (64, 1185, 610, 1635), "Crack skeleton", evidence.get("skeleton_visualization"), "Derived from the saved binary mask.")
    _panel(page2, d2, (630, 1185, 1176, 1635), "Local width visualization", evidence.get("width_visualization"), "Mask-derived pixel widths; no physical scale implied.")

    # Page 3: measurements, model metadata, assessment and limitations.
    page3, d3 = _new_page("Measurements & Assessment", inspection_id, 3)
    _text(d3, (66, 204), "Quantitative measurements", 25, NAVY, True)
    measurements = [
        ("Crack area", f"{int(record['crack_pixel_area']):,} px²" if record.get("crack_pixel_area") is not None else "Not recorded"),
        ("Crack area ratio", f"{float(record['crack_area_ratio_percent']):.4f}%" if record.get("crack_area_ratio_percent") is not None else "Not recorded"),
        ("Crack length", f"{float(record['crack_length_px']):,.2f} px" if record.get("crack_length_px") is not None else "Not recorded"),
        ("Average width", f"{float(record['avg_crack_width_px']):.2f} px" if record.get("avg_crack_width_px") is not None else "Not recorded"),
        ("Maximum width", f"{float(record['max_crack_width_px']):.2f} px" if record.get("max_crack_width_px") is not None else "Not recorded"),
        ("Crack count", str(record.get("crack_count") if record.get("crack_count") is not None else "Not recorded")),
    ]
    if calibrated:
        measurements.extend([
            ("Scale calibration", f"{float(record['mm_per_pixel']):.6f} mm/px"),
            ("Calibrated area", f"{float(record['crack_area_mm2']):,.2f} mm²" if record.get("crack_area_mm2") is not None else "Not recorded"),
            ("Calibrated length", f"{float(record['crack_length_mm']):,.2f} mm" if record.get("crack_length_mm") is not None else "Not recorded"),
            ("Average / maximum width", f"{float(record['avg_crack_width_mm']):.3f} / {float(record['max_crack_width_mm']):.3f} mm" if record.get("avg_crack_width_mm") is not None and record.get("max_crack_width_mm") is not None else "Not recorded"),
        ])
    rows = (len(measurements) + 1) // 2
    table_bottom = 245 + 53 + rows * 55
    d3.rounded_rectangle((64, 245, 1176, table_bottom), radius=14, fill=PALE, outline=LINE, width=2)
    for offset in (22, 578):
        _text(d3, (64 + offset, 258), "MEASUREMENT", 15, BLUE, True)
        _text(d3, (64 + offset + 210, 258), "SAVED VALUE", 15, BLUE, True)
    for i, (label, value) in enumerate(measurements):
        row = i % rows
        col = i // rows
        x = 64 + col * 556
        y = 288 + row * 55
        d3.line((x + 16, y + 45, x + 540, y + 45), fill=LINE, width=1)
        _text(d3, (x + 22, y + 8), label, 17, MUTED, True)
        value_font = _font(18, True)
        value_lines = _wrap(d3, value, 325, value_font)
        for line_index, line in enumerate(value_lines[:2]):
            d3.text((x + 232, y + 5 + line_index * 22), line, font=value_font, fill=INK)

    model_y = table_bottom + 22
    _text(d3, (66, model_y), "Model and acquisition", 25, NAVY, True)
    _info_card(d3, (64, model_y + 40, 1176, model_y + 300), "Model details", [
        ("Model / checkpoint", f"{record.get('model_version') or 'Not recorded'} / {record.get('model_checkpoint') or 'path not recorded'}"),
        ("Input resolution", " × ".join(str(x) for x in record.get("input_resolution") or []) + " px" if record.get("input_resolution") else "Not recorded"),
        ("Probability threshold", f"{float(record['probability_threshold']):.3f}" if record.get("probability_threshold") is not None else "Not recorded"),
        ("Inference time", f"{float(record['inference_ms']):.2f} ms" if record.get("inference_ms") is not None else "Not recorded"),
        ("Calibration", f"Valid scale: {record.get('mm_per_pixel')} mm/px" if calibrated else "Uncalibrated; pixel measurements only"),
    ])

    assessment_y = model_y + 325
    _text(d3, (66, assessment_y), "Assessment and recommended action", 25, NAVY, True)
    char_count = record.get("crack_count")
    area = record.get("crack_pixel_area")
    area_text = f"{int(area):,}" if area is not None else "an unrecorded number of"
    count_text = str(char_count) if char_count is not None else "an unrecorded number of"
    observations = f"Saved mask indicates {area_text} crack pixels across {count_text} connected component(s). Pixel width values are estimates derived from the segmentation mask."
    _info_card(d3, (64, assessment_y + 40, 1176, assessment_y + 180), "Observed characteristics", [("Observation", observations)])
    severity_y = assessment_y + 198
    _info_card(d3, (64, severity_y, 1176, severity_y + 205), "Severity / follow-up", [
        ("Severity", "Not assigned; no validated severity standard or assessment method is configured."),
        ("Recommended action", "Review the original photograph and saved segmentation evidence. Follow-up timing or maintenance action was not recorded; obtain qualified engineering review."),
    ])
    limitations_y = severity_y + 222
    d3.rounded_rectangle((64, limitations_y, 1176, 1648), radius=12, fill=(255, 248, 231), outline=(230, 197, 127), width=2)
    _text(d3, (86, limitations_y + 18), "Limitations and human review", 20, NAVY, True)
    limitation = "Surface images do not establish crack depth. Probability colors are uncalibrated model outputs, not confidence or uncertainty. Physical quantities are shown only with valid saved scale calibration. AI evidence requires review by a qualified structural engineer."
    for idx, line in enumerate(_wrap(d3, limitation, 1045, _font(17))[:5]):
        _text(d3, (86, limitations_y + 52 + idx * 25), line, 17, INK)

    if sample_watermark:
        for page in (page1, page2, page3):
            watermark = ImageDraw.Draw(page)
            watermark.rounded_rectangle((855, 32, 1174, 87), radius=12, fill=(157, 40, 47))
            _text(watermark, (870, 48), "SYNTHETIC QA SAMPLE", 18, WHITE, True)

    out = BytesIO()
    page1.save(out, format="PDF", save_all=True, append_images=[page2, page3], resolution=160.0, quality=95)
    return out.getvalue()
