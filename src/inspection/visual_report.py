"""Image-rich, multi-page PDF reports built from persisted inspection records."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

PAGE_SIZE = (1240, 1754)
NAVY = (19, 39, 66)
BLUE = (36, 104, 166)
PALE = (239, 244, 248)
INK = (34, 47, 62)
MUTED = (93, 108, 123)
WHITE = (255, 255, 255)
LINE = (207, 217, 226)
GOLD = (255, 248, 231)

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
FONT_BOLD_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _text(draw, xy, value, size=22, color=INK, bold=False):
    draw.text(xy, str(value), font=_font(size, bold), fill=color)


def _wrap(draw, text, width, font):
    words = str(text).split()
    rows = []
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


def _new_page(section, inspection_id, page_num, total_pages=6):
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


def _fit_image(image, size):
    if image is None:
        return None
    im = image.convert("RGB")
    return ImageOps.contain(im, size, method=Image.Resampling.LANCZOS)


def _panel(page, draw, box, title, image, note=""):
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


def _info_card(draw, box, title, rows):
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


def _paragraph(draw, x, y, width, text, size=18, color=INK, bold=False, max_lines=None):
    font = _font(size, bold)
    lines = _wrap(draw, text, width, font)
    if max_lines is not None:
        lines = lines[:max_lines]
    for line in lines:
        draw.text((x, y), line, font=font, fill=color)
        y += size + 7
    return y


def render_visual_inspection_pdf(record, structure=None, evidence=None, sample_watermark=False):
    inspection_id = str(record.get("inspection_id") or "Inspection")
    structure = structure or {}
    evidence = evidence or {}
    original = evidence.get("original_image")
    mask = evidence.get("binary_mask")
    mask_image = evidence.get("binary_mask_image")
    if mask_image is None and mask is not None:
        import numpy as np

        mask_image = Image.fromarray((np.asarray(mask) > 0).astype("uint8") * 255, mode="L")
    calibrated = bool(record.get("calibrated")) and record.get("mm_per_pixel") is not None and float(record.get("mm_per_pixel") or 0) > 0
    total_pages = 6

    # Page 1
    page1, d1 = _new_page("Surface Crack Inspection Report", inspection_id, 1, total_pages)
    _text(d1, (66, 204), "EXECUTIVE SUMMARY", 19, BLUE, True)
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
    d1.rounded_rectangle((64, 1540, 1176, 1648), radius=12, fill=GOLD, outline=(230, 197, 127), width=2)
    _text(d1, (86, 1558), "Review note", 20, NAVY, True)
    note = record.get("inspection_notes") or "No inspector notes were saved for this inspection."
    for idx, line in enumerate(_wrap(d1, note, 1045, _font(18))[:2]):
        _text(d1, (86, 1590 + idx * 25), line, 18, INK)

    # Page 2
    page2, d2 = _new_page("Segmentation Evidence", inspection_id, 2, total_pages)
    _panel(page2, d2, (64, 205, 610, 690), "Original photograph", original)
    _panel(page2, d2, (630, 205, 1176, 690), "Crack overlay", evidence.get("overlay"))
    mask_title = "Saved binary crack mask" if record.get("model_version") else "Saved binary mask"
    _panel(page2, d2, (64, 715, 610, 1160), mask_title, mask_image)
    _panel(page2, d2, (630, 715, 1176, 1160), "Crack probability visualization", evidence.get("probability_visualization"), "Uncalibrated model probability; not an uncertainty explanation.")
    _panel(page2, d2, (64, 1185, 610, 1635), "Crack skeleton", evidence.get("skeleton_visualization"), "Derived from the saved binary mask.")
    _panel(page2, d2, (630, 1185, 1176, 1635), "Local width visualization", evidence.get("width_visualization"), "Mask-derived pixel widths; no physical scale implied.")

    # Page 3: Explainable AI
    page3, d3 = _new_page("Explainable AI", inspection_id, 3, total_pages)
    y = 210
    y = _paragraph(d3, 66, y, 1110, "The U-Net segmentation model predicts, for each pixel, the probability that the pixel belongs to a crack. A threshold converts this probability map into a binary mask. The mask is then used for measurements. The probability map is an uncalibrated model output, not a confidence score or uncertainty estimate.", 18)
    y += 12
    y = _paragraph(d3, 66, y, 1110, "Grad-CAM is generated from model activations when classifier weights are available. It highlights image regions influencing the model decision. If Grad-CAM is unavailable for this result, that limitation is stated rather than inventing an explanation.", 18)
    y += 12
    _info_card(d3, (64, y, 1176, y + 230), "Model output interpretation", [
        ("Probability map", "Per-pixel uncalibrated likelihood of crack membership."),
        ("Threshold", f"{float(record['probability_threshold']):.3f}" if record.get("probability_threshold") is not None else "Not recorded"),
        ("Binary mask", "Pixels above threshold become crack pixels."),
        ("Grad-CAM", "Available only if classifier weights are loaded; otherwise not generated."),
    ])
    gradcam = evidence.get("gradcam")
    y += 250
    if gradcam is not None:
        _panel(page3, d3, (64, y, 1176, 1635), "Grad-CAM visualization", gradcam, "Model attention visualization; not a calibrated confidence map.")
    else:
        d3.rounded_rectangle((64, y, 1176, y + 120), radius=12, fill=PALE, outline=LINE, width=2)
        _text(d3, (86, y + 20), "Grad-CAM unavailable", 22, NAVY, True)
        _paragraph(d3, 86, y + 60, 1060, "Grad-CAM was not generated for this inspection because classifier weights or a compatible model were not available. The report does not invent a Grad-CAM explanation.", 18)

    # Page 4: measurements
    page4, d4 = _new_page("Measurements", inspection_id, 4, total_pages)
    _text(d4, (66, 204), "Quantitative measurements", 25, NAVY, True)
    measurements = [
        ("Crack area", f"{int(record['crack_pixel_area']):,} px²" if record.get("crack_pixel_area") is not None else "Not recorded", "Total crack pixels in the binary mask."),
        ("Crack area ratio", f"{float(record['crack_area_ratio_percent']):.4f}%" if record.get("crack_area_ratio_percent") is not None else "Not recorded", "Crack pixels divided by total image pixels."),
        ("Crack length", f"{float(record['crack_length_px']):,.2f} px" if record.get("crack_length_px") is not None else "Not recorded", "Skeleton path length in pixels."),
        ("Average width", f"{float(record['avg_crack_width_px']):.2f} px" if record.get("avg_crack_width_px") is not None else "Not recorded", "Mean local width from the mask."),
        ("Maximum width", f"{float(record['max_crack_width_px']):.2f} px" if record.get("max_crack_width_px") is not None else "Not recorded", "Largest local width from the mask."),
        ("Crack count", str(record.get("crack_count") if record.get("crack_count") is not None else "Not recorded"), "Connected crack components."),
    ]
    if calibrated:
        measurements.extend([
            ("Scale calibration", f"{float(record['mm_per_pixel']):.6f} mm/px", "User-supplied scale."),
            ("Calibrated area", f"{float(record['crack_area_mm2']):,.2f} mm²" if record.get("crack_area_mm2") is not None else "Not recorded", "Pixel area converted using scale."),
            ("Calibrated length", f"{float(record['crack_length_mm']):,.2f} mm" if record.get("crack_length_mm") is not None else "Not recorded", "Pixel length converted using scale."),
            ("Calibrated widths", f"{float(record['avg_crack_width_mm']):.3f} / {float(record['max_crack_width_mm']):.3f} mm" if record.get("avg_crack_width_mm") is not None and record.get("max_crack_width_mm") is not None else "Not recorded", "Average / maximum width converted using scale."),
        ])
    y = 250
    for label, value, definition in measurements:
        d4.rounded_rectangle((64, y, 1176, y + 78), radius=10, fill=PALE, outline=LINE, width=1)
        _text(d4, (84, y + 12), label, 19, NAVY, True)
        _text(d4, (420, y + 12), value, 19, INK, True)
        _paragraph(d4, 84, y + 40, 1070, definition, 15, MUTED)
        y += 92
    y += 10
    _info_card(d4, (64, y, 1176, y + 170), "Measurement interpretation", [
        ("Pixel vs physical", "Pixel measurements are always available. Physical measurements require a valid mm_per_pixel scale."),
        ("Limitations", "Width and length are derived from the segmentation mask and may be affected by image resolution and threshold."),
    ])

    # Page 5: engineering assessment
    page5, d5 = _new_page("Engineering Assessment", inspection_id, 5, total_pages)
    area = record.get("crack_pixel_area")
    char_count = record.get("crack_count")
    area_text = f"{int(area):,}" if area is not None else "an unrecorded number of"
    count_text = str(char_count) if char_count is not None else "an unrecorded number of"
    observations = f"Saved mask indicates {area_text} crack pixels across {count_text} connected component(s). Pixel width values are estimates derived from the segmentation mask."
    y = 210
    _text(d5, (66, y), "Observed characteristics", 25, NAVY, True)
    y += 40
    _info_card(d5, (64, y, 1176, y + 150), "Observation", [("Observation", observations)])
    y += 175
    _text(d5, (66, y), "Recommended follow-up", 25, NAVY, True)
    y += 40
    _info_card(d5, (64, y, 1176, y + 150), "Follow-up", [
        ("Recommended action", "Review the original photograph and saved segmentation evidence. Obtain qualified engineering review before maintenance decisions."),
        ("Severity", "Not assigned; no validated severity standard or assessment method is configured."),
    ])
    y += 175
    d5.rounded_rectangle((64, y, 1176, 1648), radius=12, fill=GOLD, outline=(230, 197, 127), width=2)
    _text(d5, (86, y + 18), "Limitations and human review", 20, NAVY, True)
    limitation = "Surface images do not establish crack depth. Probability colors are uncalibrated model outputs, not confidence or uncertainty. Physical quantities are shown only with valid saved scale calibration. AI evidence requires review by a qualified structural engineer."
    _paragraph(d5, 86, y + 52, 1045, limitation, 17, INK)

    # Page 6: technical details
    page6, d6 = _new_page("Technical Details", inspection_id, 6, total_pages)
    _info_card(d6, (64, 210, 1176, 500), "Model and acquisition", [
        ("Model / checkpoint", f"{record.get('model_version') or 'Not recorded'} / {record.get('model_checkpoint') or 'path not recorded'}"),
        ("Input resolution", " × ".join(str(x) for x in record.get("input_resolution") or []) + " px" if record.get("input_resolution") else "Not recorded"),
        ("Probability threshold", f"{float(record['probability_threshold']):.3f}" if record.get("probability_threshold") is not None else "Not recorded"),
        ("Inference time", f"{float(record['inference_ms']):.2f} ms" if record.get("inference_ms") is not None else "Not recorded"),
        ("Calibration", f"Valid scale: {record.get('mm_per_pixel')} mm/px" if calibrated else "Uncalibrated; pixel measurements only"),
        ("Original image file", record.get("original_filename") or "Not recorded"),
    ])
    _text(d6, (66, 530), "Technical notes", 25, NAVY, True)
    _paragraph(d6, 66, 575, 1110, "Preprocessing and measurement methodology are recorded in the inspection result. The segmentation mask is generated by the U-Net model and thresholded. Measurements are derived from that mask. No structural severity is assigned.", 18)

    if sample_watermark:
        for page in (page1, page2, page3, page4, page5, page6):
            watermark = ImageDraw.Draw(page)
            watermark.rounded_rectangle((855, 32, 1174, 87), radius=12, fill=(157, 40, 47))
            _text(watermark, (870, 48), "SYNTHETIC QA SAMPLE", 18, WHITE, True)

    out = BytesIO()
    page1.save(out, format="PDF", save_all=True, append_images=[page2, page3, page4, page5, page6], resolution=160.0, quality=95)
    return out.getvalue()
