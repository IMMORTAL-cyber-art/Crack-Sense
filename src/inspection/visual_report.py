"""Image-rich, six-page Pillow PDF reports from inspection records and evidence."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.config import load_settings


DPI = 160
PAGE_SIZE = (1240, 1754)
MARGIN = 64
CONTENT_WIDTH = PAGE_SIZE[0] - MARGIN * 2
CONTENT_BOTTOM = 1645
NAVY = (19, 39, 66)
BLUE = (36, 104, 166)
PALE = (239, 244, 248)
INK = (34, 47, 62)
MUTED = (93, 108, 123)
WHITE = (255, 255, 255)
LINE = (207, 217, 226)
GOLD = (255, 248, 231)
GOLD_LINE = (230, 197, 127)

# Pixel sizes correspond to the target point sizes at the PDF's 160-DPI canvas.
FONT_TITLE = round(42 * DPI / 72)
FONT_PAGE = round(30 * DPI / 72)
FONT_SECTION = round(24 * DPI / 72)
FONT_BODY = round(20 * DPI / 72)
FONT_TABLE = round(18 * DPI / 72)
FONT_CAPTION = round(16 * DPI / 72)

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
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text(draw, xy, value, size=FONT_BODY, color=INK, bold=False):
    draw.text(xy, str(value), font=_font(size, bold), fill=color)


def _wrap(draw, text, width, font):
    rows = []
    for paragraph in str(text).splitlines() or [""]:
        words = paragraph.split()
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            if draw.textbbox((0, 0), trial, font=font)[2] <= width:
                current = trial
                continue
            if current:
                rows.append(current)
            current = ""
            while draw.textbbox((0, 0), word, font=font)[2] > width and len(word) > 1:
                split_at = len(word) - 1
                while split_at > 1 and draw.textbbox((0, 0), word[:split_at], font=font)[2] > width:
                    split_at -= 1
                rows.append(word[:split_at])
                word = word[split_at:]
            current = word
        if current:
            rows.append(current)
        elif not words:
            rows.append("")
    return rows or [""]


def _paragraph(draw, x, y, width, text, size=FONT_BODY, color=INK, bold=False, line_gap=7):
    font = _font(size, bold)
    line_height = size + line_gap
    for line in _wrap(draw, text, width, font):
        draw.text((x, y), line, font=font, fill=color)
        y += line_height
    return y


def _new_page(section, inspection_id, page_num, total_pages=6):
    page = Image.new("RGB", PAGE_SIZE, WHITE)
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, PAGE_SIZE[0], 112), fill=NAVY)
    _text(draw, (MARGIN, 30), "CRACK SENSE  /  STRUCTURAL CONCRETE INSPECTION", 24, WHITE, True)
    _text(draw, (MARGIN, 132), section, FONT_PAGE, NAVY, True)
    draw.line((MARGIN, 187, PAGE_SIZE[0] - MARGIN, 187), fill=BLUE, width=4)
    draw.line((MARGIN, 1687, PAGE_SIZE[0] - MARGIN, 1687), fill=LINE, width=2)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    _text(draw, (MARGIN, 1705), f"Inspection {inspection_id}  |  Generated {generated}", FONT_CAPTION, MUTED)
    _text(draw, (1030, 1705), f"Page {page_num} of {total_pages}", FONT_CAPTION, MUTED)
    return page, draw


def _as_image(value):
    if value is None:
        return None
    try:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        return Image.fromarray(np.asarray(value)).convert("RGB")
    except (TypeError, ValueError, OSError):
        return None


def _fit_image(image, size):
    image = _as_image(image)
    if image is None:
        return None
    return ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)


def _value(value):
    return "Not recorded" if value is None or value == "" else str(value)


def _info_card(page, draw, x, y, width, title, rows, label_width=None, fill=PALE):
    pad = 22
    title_size = FONT_SECTION
    body_size = FONT_BODY
    label_font = _font(FONT_TABLE, True)
    value_font = _font(body_size)
    label_width = label_width or min(260, max(170, width // 4))
    value_width = width - pad * 2 - label_width - 20
    row_layout = []
    row_height = body_size + 13
    for label, value in rows:
        label_lines = _wrap(draw, f"{label}:", label_width, label_font)
        value_lines = _wrap(draw, _value(value), value_width, value_font)
        line_count = max(len(label_lines), len(value_lines))
        row_layout.append((label_lines, value_lines, line_count * row_height))
    height = 20 + title_size + 20 + sum(item[2] + 9 for item in row_layout) + 16
    box = (x, y, x + width, y + height)
    draw.rounded_rectangle(box, radius=12, fill=fill, outline=LINE, width=2)
    _text(draw, (x + pad, y + 16), title, title_size, NAVY, True)
    row_y = y + 22 + title_size + 16
    for label_lines, value_lines, row_h in row_layout:
        for index, line in enumerate(label_lines):
            draw.text((x + pad, row_y + index * row_height), line, font=label_font, fill=MUTED)
        for index, line in enumerate(value_lines):
            draw.text((x + pad + label_width + 20, row_y + index * row_height), line, font=value_font, fill=INK)
        row_y += row_h + 9
    return y + height


def _section_heading(draw, x, y, title):
    _text(draw, (x, y), title, FONT_SECTION, NAVY, True)
    return y + FONT_SECTION + 18


def _image_card(page, draw, x, y, width, title, image, note="", max_image_height=340, unavailable=None):
    image = _as_image(image)
    pad = 18
    title_height = FONT_TABLE + 22
    note_font = _font(FONT_CAPTION)
    note_lines = _wrap(draw, note, width - pad * 2, note_font) if note else []
    if image is None:
        message = unavailable or "This visualization was not saved for this inspection."
        message_lines = _wrap(draw, message, width - pad * 2, _font(FONT_TABLE))
        height = 18 + title_height + 12 + len(message_lines) * (FONT_TABLE + 7) + len(note_lines) * (FONT_CAPTION + 6) + 24
        height = min(height, 120)
        box = (x, y, x + width, y + height)
        draw.rounded_rectangle(box, radius=12, fill=WHITE, outline=LINE, width=2)
        _text(draw, (x + pad, y + 14), title, FONT_TABLE, NAVY, True)
        message_y = y + 18 + title_height
        for line in message_lines:
            _text(draw, (x + pad, message_y), line, FONT_TABLE, MUTED)
            message_y += FONT_TABLE + 7
        for line in note_lines:
            _text(draw, (x + pad, message_y + 3), line, FONT_CAPTION, MUTED)
            message_y += FONT_CAPTION + 6
        return height

    fitted = _fit_image(image, (width - pad * 2, max_image_height))
    note_height = len(note_lines) * (FONT_CAPTION + 6)
    height = 18 + title_height + 10 + fitted.height + (12 + note_height if note_lines else 18)
    box = (x, y, x + width, y + height)
    draw.rounded_rectangle(box, radius=12, fill=WHITE, outline=LINE, width=2)
    _text(draw, (x + pad, y + 14), title, FONT_TABLE, NAVY, True)
    image_x = x + (width - fitted.width) // 2
    page.paste(fitted, (image_x, y + 18 + title_height))
    note_y = y + 18 + title_height + 10 + fitted.height + 8
    for line in note_lines:
        _text(draw, (x + pad, note_y), line, FONT_CAPTION, MUTED)
        note_y += FONT_CAPTION + 6
    return height


def _format_metric(record, key, precision=2, suffix=""):
    value = record.get(key)
    if value is None:
        return "Not recorded"
    if isinstance(value, (int, float)):
        if precision is None:
            return f"{int(value):,}{suffix}"
        return f"{float(value):,.{precision}f}{suffix}"
    return f"{value}{suffix}"


def _calibrated(record):
    try:
        return bool(record.get("calibrated")) and float(record.get("mm_per_pixel") or 0) > 0
    except (TypeError, ValueError):
        return False


def _measurement_value(record, pixel_key, pixel_precision, pixel_unit, physical_key=None, physical_precision=2, physical_unit=""):
    pixel = _format_metric(record, pixel_key, pixel_precision, pixel_unit)
    if _calibrated(record) and physical_key and record.get(physical_key) is not None:
        physical = _format_metric(record, physical_key, physical_precision, physical_unit)
        return f"{pixel}  |  {physical}"
    return pixel


def _measurement_rows(record, min_component_pixels):
    return [
        ("Crack area", _measurement_value(record, "crack_pixel_area", None, " px^2", "crack_area_mm2", 2, " mm^2"),
         "Count of nonzero pixels in the binary mask.", "Larger pixel area means more mask pixels were classified as crack.", "It is a pixel count, not physical surface area without valid calibration; threshold and mask errors change it."),
        ("Crack area ratio", _format_metric(record, "crack_area_ratio_percent", 4, "%"),
         "Crack pixels divided by all image pixels, multiplied by 100.", "Fraction of this image classified as crack.", "It is relative to the photographed frame and is sensitive to framing, resolution, threshold and mask quality."),
        ("Crack length", _measurement_value(record, "crack_length_px", 2, " px", "crack_length_mm", 2, " mm"),
         "Length of the skeleton's 8-connected edges: orthogonal edges count 1 px and diagonals sqrt(2) px; a single isolated skeleton pixel counts 1 px.", "Approximate traced extent of the segmented regions.", "Branching, broken or merged masks affect the skeleton and resulting length."),
        ("Average crack width", _measurement_value(record, "avg_crack_width_px", 2, " px", "avg_crack_width_mm", 3, " mm"),
         "Total crack pixel area divided by skeleton length.", "Mask-derived mean width in pixel space.", "It is an estimate affected by segmentation boundaries, image resolution and threshold."),
        ("Maximum crack width", _measurement_value(record, "max_crack_width_px", 2, " px", "max_crack_width_mm", 3, " mm"),
         "Twice the maximum distance-transform value sampled along the skeleton.", "Largest local mask width estimate.", "A single irregular or merged mask region can determine the maximum; it is not a structural severity rating."),
        ("Connected crack components", _format_metric(record, "crack_count", None),
         f"8-connected components in the binary mask, excluding components below the configured {min_component_pixels}-pixel minimum.", "Count of separate retained mask regions.", "Nearby cracks may merge and one crack may fragment; this is a mask component count, not a crack diagnosis."),
    ]


def _measurement_card(page, draw, x, y, width, name, value, method, interpretation, limitation):
    pad = 18
    value_font = _font(FONT_TABLE, True)
    title_width = width - pad * 2 - 25
    title_lines = _wrap(draw, name, title_width, value_font)
    value_lines = _wrap(draw, value, width - pad * 2, value_font)
    body_font = _font(FONT_CAPTION)
    body_width = width - pad * 2
    method_lines = _wrap(draw, f"Calculation: {method}", body_width, body_font)
    interpretation_lines = _wrap(draw, f"Interpretation / limitation: {interpretation} {limitation}", body_width, body_font)
    row_height = FONT_CAPTION + 6
    height = 16 + max(len(title_lines) * (FONT_TABLE + 5), len(value_lines) * (FONT_TABLE + 5)) + 8
    height += (len(method_lines) + len(interpretation_lines)) * row_height + 16
    draw.rounded_rectangle((x, y, x + width, y + height), radius=10, fill=PALE, outline=LINE, width=1)
    text_y = y + 14
    for line in title_lines:
        _text(draw, (x + pad, text_y), line, FONT_TABLE, NAVY, True)
        text_y += FONT_TABLE + 5
    for line in value_lines:
        _text(draw, (x + pad, text_y), line, FONT_TABLE, INK, True)
        text_y += FONT_TABLE + 5
    text_y += 4
    for line in method_lines:
        _text(draw, (x + pad, text_y), line, FONT_CAPTION, INK)
        text_y += row_height
    for line in interpretation_lines:
        _text(draw, (x + pad, text_y), line, FONT_CAPTION, MUTED)
        text_y += row_height
    return y + height


def _technical_settings(record):
    try:
        settings = load_settings()
    except (OSError, ValueError, KeyError):
        return {}, {}
    models = settings.get("segmentation_models", {})
    version = str(record.get("model_version") or "")
    checkpoint = Path(str(record.get("model_checkpoint") or "")).name
    matched = next((
        item for item in models.values()
        if (version and item.get("model_version") == version)
        or (checkpoint and Path(str(item.get("checkpoint") or "")).name == checkpoint)
    ), {})
    return settings, matched


def render_visual_inspection_pdf(record, structure=None, evidence=None, sample_watermark=False):
    """Render a six-page report from the supplied record and saved visual evidence."""
    record = record or {}
    structure = structure or {}
    evidence = evidence or {}
    inspection_id = str(record.get("inspection_id") or "Inspection")
    original = _as_image(evidence.get("original_image"))
    mask_image = _as_image(evidence.get("binary_mask_image"))
    if mask_image is None and evidence.get("binary_mask") is not None:
        try:
            mask_array = (np.asarray(evidence["binary_mask"]) > 0).astype(np.uint8) * 255
            mask_image = Image.fromarray(mask_array, mode="L").convert("RGB")
        except (TypeError, ValueError):
            mask_image = None
    calibrated = _calibrated(record)
    pages = []

    # Page 1: a standalone summary with the primary image and recorded findings.
    page, draw = _new_page("Executive Summary", inspection_id, 1)
    pages.append(page)
    y = 207
    _text(draw, (MARGIN, y), "Surface Crack Inspection Report", FONT_TITLE, NAVY, True)
    y += FONT_TITLE + 15
    project = structure.get("name") or record.get("structure_id") or "Project / structure not recorded"
    _text(draw, (MARGIN, y), project, FONT_SECTION, INK, True)
    y += FONT_SECTION + 18
    location = record.get("inspection_location") or structure.get("inspection_location") or "Not recorded"
    image_size = f"{original.width} x {original.height} px" if original else "Unavailable"
    y = _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Inspection identification", [
        ("Inspection ID", inspection_id),
        ("Inspection date", record.get("inspection_date")),
        ("Component / location", location),
        ("Concrete component", structure.get("structure_type")),
        ("Original image / dimensions", f"{record.get('original_filename') or 'Filename not recorded'} / {image_size}"),
    ], label_width=310) + 16
    image_height = _image_card(
        page, draw, MARGIN, y, CONTENT_WIDTH, "Original concrete photograph", original,
        "Original source image used for this inspection; model evidence appears on page 2.", max_image_height=270,
        unavailable="The original inspection photograph is missing or unreadable.",
    )
    y += image_height + 16
    detected = record.get("crack_detected")
    detection_text = "Crack detected" if detected is True else "No crack detected" if detected is False else "Not recorded"
    y = _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Recorded segmentation findings", [
        ("Mask result / components", f"{detection_text}; {_value(record.get('crack_count'))} component(s)"),
        ("Crack area / area ratio", f"{_format_metric(record, 'crack_pixel_area', None, ' px^2')} / {_format_metric(record, 'crack_area_ratio_percent', 4, '%')}"),
        ("Length / mean width / maximum width", f"{_format_metric(record, 'crack_length_px', 2, ' px')} / {_format_metric(record, 'avg_crack_width_px', 2, ' px')} / {_format_metric(record, 'max_crack_width_px', 2, ' px')}"),
    ]) + 14
    note = record.get("inspection_notes") or "No inspector notes were saved for this inspection."
    _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Review and limitations", [
        ("Record note", note),
        ("Use", "AI segmentation is supporting evidence, not safety certification. Surface images do not establish crack depth; qualified human review is required."),
    ], fill=GOLD)

    # Page 2: evidence cards size to the real image and compactly explain missing assets.
    page, draw = _new_page("Segmentation Evidence", inspection_id, 2)
    pages.append(page)
    y = 210
    gap = 18
    col_gap = 20
    col_width = (CONTENT_WIDTH - col_gap) // 2
    evidence_rows = [
        (("Original photograph", original, "Preserved source image; no prediction is implied."),
         ("Crack overlay", evidence.get("overlay"), "Model-predicted mask over the source image; not ground truth."), 330),
        (("Binary crack mask", mask_image, "White pixels are predicted crack regions; black pixels are background."),
         ("Crack probability visualization", evidence.get("probability_visualization"), "Per-pixel model output; not calibrated confidence or uncertainty."), 330),
        (("Crack skeleton", evidence.get("skeleton_visualization"), "Mask-derived medial trace used by the pixel-length calculation."),
         ("Local width visualization", evidence.get("width_visualization"), "Mask-derived pixel widths; physical scale is not implied."), 260),
    ]
    for left, right, max_height in evidence_rows:
        left_height = _image_card(page, draw, MARGIN, y, col_width, *left, max_image_height=max_height)
        right_x = MARGIN + col_width + col_gap
        right_height = _image_card(page, draw, right_x, y, col_width, *right, max_image_height=max_height)
        y += max(left_height, right_height) + gap

    # Page 3: explain the U-Net outputs and the separate classifier's Grad-CAM.
    page, draw = _new_page("Explainable AI", inspection_id, 3)
    pages.append(page)
    y = 210
    y = _paragraph(draw, MARGIN, y, CONTENT_WIDTH,
        "Crack geometry and measurements come from the U-Net mask. Grad-CAM, when supplied, belongs to a separate image-classification model.",
        FONT_BODY)
    y += 12
    y = _section_heading(draw, MARGIN, y, "U-Net architecture")
    col_gap = 18
    col_width = (CONTENT_WIDTH - col_gap) // 2
    top_left = _info_card(page, draw, MARGIN, y, col_width, "Encoder and feature extraction", [
        ("Stages", "Four DoubleConv levels: 64, 128, 256 and 512 feature channels."),
        ("Operations", "Two 3 x 3 convolution, batch-normalization and ReLU sequences per level; max pooling downsamples between levels."),
    ], label_width=150)
    top_right = _info_card(page, draw, MARGIN + col_width + col_gap, y, col_width, "Bottleneck and decoder", [
        ("Bottleneck", "DoubleConv at 1024 channels."),
        ("Skip connections", "Transposed convolutions upsample; matching encoder features are concatenated and refined by DoubleConv."),
    ], label_width=150)
    y = max(top_left, top_right) + 14
    y = _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Pixel-level output", [
        ("Output layer", "A final 1 x 1 convolution emits one logit per pixel. Sigmoid gives crack-membership probability; thresholding produces the binary mask."),
    ]) + 18
    col_width = (CONTENT_WIDTH - col_gap) // 2
    left_bottom = _info_card(page, draw, MARGIN, y, col_width, "Probability map", [
        ("Meaning", "Per-pixel sigmoid output for crack membership."),
        ("Threshold", f"{_format_metric(record, 'probability_threshold', 3)}; values at or above it enter the mask."),
        ("Caveat", "Not necessarily calibrated confidence; not an uncertainty estimate."),
    ], label_width=135)
    right_bottom = _info_card(page, draw, MARGIN + col_width + col_gap, y, col_width, "Binary mask", [
        ("Meaning", "White pixels are predicted cracks; black pixels are background."),
        ("Use", "Area, ratio, skeleton length, width and components are derived from this mask."),
        ("Caveat", "Mask quality, threshold and image resolution affect every derived measurement."),
    ], label_width=135)
    y = max(left_bottom, right_bottom) + 18
    gradcam = evidence.get("gradcam")
    if gradcam is not None:
        _section_heading(draw, MARGIN, y, "Grad-CAM: separate classifier attribution")
        y += FONT_SECTION + 2
        _image_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Supplied Grad-CAM overlay", gradcam,
            "Actual overlay supplied with this inspection. Highlighting indicates regions influencing a classifier output; it is not a pixel-accurate crack mask, calibrated confidence score or U-Net explanation.",
            max_image_height=300)
    else:
        _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Grad-CAM unavailable", [
            ("Availability", "No overlay was supplied or saved; no heatmap is fabricated."),
            ("What it represents", "Classifier Grad-CAM weights feature-map activations by gradients to highlight influential regions. It is not a pixel-accurate crack mask or calibrated confidence score, and does not explain U-Net segmentation."),
        ])

    # Page 4: actual saved metrics with source-code formulas and limitations.
    page, draw = _new_page("Quantitative Measurements", inspection_id, 4)
    pages.append(page)
    y = 210
    y = _paragraph(draw, MARGIN, y, CONTENT_WIDTH,
        "Values below are copied from the inspection record. Pixel-space values describe the stored segmentation mask; physical units appear only when that record contains a valid positive scale calibration.",
        FONT_BODY)
    y += 14
    settings, _ = _technical_settings(record)
    min_component_pixels = settings.get("unet", {}).get("min_crack_pixels", 10)
    for name, value, method, interpretation, limitation in _measurement_rows(record, min_component_pixels):
        y = _measurement_card(page, draw, MARGIN, y, CONTENT_WIDTH, name, value, method, interpretation, limitation) + 10
    calibration_value = f"{record.get('mm_per_pixel')} mm/px" if calibrated else "Not calibrated; report pixel measurements only"
    _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Calibration and interpretation", [
        ("Saved scale", calibration_value),
        ("Physical values", "Only the stored calibrated area, length and widths are shown alongside pixel values. No scale is inferred from image dimensions."),
    ])

    # Page 5: evidence-led assessment without a severity classification.
    page, draw = _new_page("Engineering Assessment", inspection_id, 5)
    pages.append(page)
    y = 210
    y = _section_heading(draw, MARGIN, y, "Observed image characteristics")
    col_gap = 20
    col_width = 390
    image_h = _image_card(page, draw, MARGIN, y, col_width, "Inspection photograph", original,
        "Source image; visual review remains necessary.", max_image_height=300,
        unavailable="No readable original photograph was supplied.")
    findings_x = MARGIN + col_width + col_gap
    findings_width = CONTENT_WIDTH - col_width - col_gap
    finding_rows = [
        ("Image", f"{image_size}; modality: {_value(record.get('modality'))}; lighting: {_value(record.get('lighting_condition'))}"),
        ("Segmentation", f"{'Crack detected' if record.get('crack_detected') is True else 'No crack detected' if record.get('crack_detected') is False else 'Result not recorded'}; {_value(record.get('crack_count'))} component(s)."),
        ("Measurements", f"Area {_format_metric(record, 'crack_pixel_area', None, ' px^2')}; ratio {_format_metric(record, 'crack_area_ratio_percent', 4, '%')}; length {_format_metric(record, 'crack_length_px', 2, ' px')}; average / maximum width {_format_metric(record, 'avg_crack_width_px', 2, ' px')} / {_format_metric(record, 'max_crack_width_px', 2, ' px')}."),
    ]
    findings_bottom = _info_card(page, draw, findings_x, y, findings_width, "Recorded findings", finding_rows, label_width=150)
    y = max(y + image_h, findings_bottom) + 18
    y = _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Recommended follow-up", [
        ("Evidence review", "Compare the original photograph, overlay and mask; verify highlighted features in the image."),
        ("Field / scale", "Re-inspect under suitable lighting. Use a higher-resolution, scale-referenced image for physical dimensions."),
        ("Human review", "A qualified professional should assess the feature and structural context. No severity classification is assigned."),
    ]) + 14
    _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Limitations and human review", [
        ("Model scope", "Surface images do not reveal crack depth or establish structural safety."),
        ("Measurement scope", "Pixel values depend on resolution, threshold and mask quality; physical values require valid saved calibration."),
        ("Decision scope", "AI output is supporting evidence only. Human engineering review is required; this application does not certify safety."),
    ], fill=GOLD)

    # Page 6: source-grounded model, preprocessing and measurement details.
    page, draw = _new_page("Technical Details", inspection_id, 6)
    pages.append(page)
    y = 210
    settings, matched_model = _technical_settings(record)
    unet_cfg = settings.get("unet", {})
    model_version = record.get("model_version") or "Not recorded"
    checkpoint = record.get("model_checkpoint") or "Not recorded"
    model_size = matched_model.get("input_size") or unet_cfg.get("input_size") or record.get("input_resolution")
    resolution = " x ".join(str(part) for part in model_size) + " px" if model_size else "Unavailable"
    threshold = record.get("probability_threshold")
    if threshold is None:
        threshold = unet_cfg.get("mask_threshold")
        threshold_text = f"{threshold} (configured default; inspection value not recorded)" if threshold is not None else "Unavailable"
    else:
        threshold_text = str(threshold)
    mean = unet_cfg.get("mean")
    std = unet_cfg.get("std")
    normalization = f"RGB; channel mean {mean}, standard deviation {std}" if mean and std else "Unavailable"
    input_size = unet_cfg.get("input_size")
    feature_stages = unet_cfg.get("features")
    architecture = "CrackUNet; 4-level encoder-decoder U-Net" if feature_stages else "CrackUNet; details unavailable"
    if feature_stages:
        architecture += f" with encoder channels {', '.join(str(item) for item in feature_stages)} and a doubled-channel bottleneck"
    calibration_text = f"Valid saved calibration: {record.get('mm_per_pixel')} mm/px" if calibrated else "Not calibrated; pixel-space measurements only"
    gradcam_text = "Supplied overlay available; generated by a separate classifier" if evidence.get("gradcam") is not None else "Not supplied / unavailable; no heatmap generated for this report"
    inference = _format_metric(record, "inference_ms", 2, " ms")
    y = _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Model and inspection configuration", [
        ("Architecture", architecture),
        ("Model version / checkpoint", f"{model_version} / {checkpoint}"),
        ("Configured input resolution", resolution),
        ("Preprocessing", f"Aspect-ratio-preserving letterbox resize and padding; {normalization}."),
        ("Inference workflow", "Model logits -> sigmoid probability map -> unpad and restore original image dimensions -> saved threshold -> binary mask -> mask-derived measurements."),
        ("Segmentation threshold", threshold_text),
        ("Inference time", inference),
        ("Measurement method", "Area counts mask pixels; length uses an 8-connected skeleton; average width is area / length; maximum width uses the distance transform; components use 8-connectivity and the configured minimum size."),
        ("Calibration", calibration_text),
        ("Grad-CAM", gradcam_text),
    ])
    y += 18
    y = _section_heading(draw, MARGIN, y, "Known limitations")
    _info_card(page, draw, MARGIN, y, CONTENT_WIDTH, "Interpretation boundaries", [
        ("Image domain", "Lighting, surface texture, blur, occlusion, perspective and image resolution can affect segmentation."),
        ("Probability", "Per-pixel outputs are not necessarily calibrated confidence and do not quantify uncertainty."),
        ("Engineering", "The image model does not measure crack depth, assign validated structural severity or certify safety."),
    ], fill=GOLD)

    if sample_watermark:
        for page in pages:
            watermark = ImageDraw.Draw(page)
            watermark.rounded_rectangle((850, 30, 1176, 84), radius=10, fill=(157, 40, 47))
            _text(watermark, (866, 45), "SDNET DATASET SAMPLE", FONT_CAPTION, WHITE, True)

    out = BytesIO()
    pages[0].save(out, format="PDF", save_all=True, append_images=pages[1:], resolution=float(DPI), quality=95)
    return out.getvalue()
