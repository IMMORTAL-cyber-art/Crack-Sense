# Crack Sense PDF Report Redesign

## Implementation

Reworked `src/inspection/visual_report.py` while preserving the public
`render_visual_inspection_pdf(record, structure=None, evidence=None,
sample_watermark=False)` signature and the existing Pillow-based PDF workflow.
The report remains six pages at 1240 x 1754 pixels and 160 DPI. Font sizes are
now converted from point targets to pixels at that DPI. Cards wrap their real
content and calculate their height from rendered lines and image dimensions.
Unavailable evidence uses compact explanatory text instead of image-sized
placeholders.

The report sections now cover executive findings and source-image metadata;
original, overlay, mask, probability, skeleton and width evidence; the actual
U-Net architecture and segmentation output; separate classifier Grad-CAM
semantics; code-based measurement formulas, units and limitations; a
non-classifying engineering review; and configuration-grounded technical
details. Physical units appear only when the record contains a valid scale.
The in-memory download and archived-inspection call paths both use the same
renderer and are covered by tests.

## Validation

- `python -m unittest discover -s tests -v`: 5 tests passed.
- Tests cover in-memory generation, archived generation through
  `MonitoringStore`, absent original/Grad-CAM/skeleton/width evidence, compact
  missing-visual fallbacks, six-page PDF output and preservation of the saved
  measurement values.
- `git diff --check`: passed.
- Generated and rendered all six pages from the final PDF, then inspected each
  page visually. No footer overlap or clipped section content was observed.
- Compared all six rendered baseline pages from the supplied
  `final_report_visual_check.pdf` with the redesigned output.

## Before And After

The supplied baseline is six raster-only pages. It had a large unavailable
photo block on page 1, image-sized gray placeholders for absent evidence on
page 2, substantial empty space and an oversized Grad-CAM area on page 3,
underfilled measurements and technical details on pages 4 and 6, and a
disproportionately large limitations panel on page 5.

The redesigned report uses point-scaled type, content-sized information cards,
image-aspect-preserving evidence cards, and compact unavailable-evidence
explanations. Measurement definitions and limitations occupy the available
page space without changing the saved values or making unsupported severity
claims. Grad-CAM is described as separate classifier attribution, not U-Net
segmentation.

## Generated Sample Report

The checkout contains no archived field inspection database. To validate the
actual inference path without inventing inspection data, the delivered report
was generated from the supplied SDNET2018 concrete deck sample using the
tracked `CrackUNet-v2-384` checkpoint:

- PDF: `outputs/reports/CrackSense_SDNET_sample_inspection_report.pdf`
- Rendered pages: `outputs/reports/final_preview/page-01.png` through
  `page-06.png`
- Image: `sdnet_deck_cracked_01.jpg`, 256 x 256 px
- Model input resolution: 384 x 384 px; saved inference threshold: 0.5
- SDNET2018 sample label: Cracked; model result for this run: empty mask
- Saved model measurements: area 0 px^2, area ratio 0%, length 0 px, mean
  width 0 px, maximum width 0 px, and 0 connected components
- Grad-CAM: unavailable; no classifier overlay was supplied

The report labels this as a dataset sample, not a field inspection, and
discloses the difference between the dataset label and model result. The sample
is validation output only; it is not evidence of inspection performance in the
field. The supplied baseline and `gen_sample.py` were not modified.

## Git Safety

Work was performed on `pdf-report-redesign`, based on fetched commit
`85ba3b7`. No changes were made to `master`, checkpoints, datasets, model
algorithms, or deployment configuration. No push or merge was performed.