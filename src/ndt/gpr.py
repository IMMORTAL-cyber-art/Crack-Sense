"""
Ground Penetrating Radar (GPR) NDT module.

Supports importing processed GPR radargram images or CSV trace/profile tables.
Depth estimation is ONLY computed when both dielectric constant calibration
(`dielectric_constant > 0`) and a verified reflection two-way travel time
(`picked_twtt_ns > 0`) are supplied.
"""

from __future__ import annotations

from io import BytesIO, StringIO
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.imaging.loader import ImageValidationError, load_and_validate_image
from src.ndt.schema import NDTInspectionRecord


SPEED_OF_LIGHT_M_PER_NS = 0.299792458


def estimate_gpr_depth_m(
    two_way_travel_time_ns: float | None,
    dielectric_constant: float | None,
    ground_truth_verified: bool = False,
) -> float | None:
    """
    Estimate reflector depth d = (c * t) / (2 * sqrt(epsilon_r)).
    Returns None unless calibration (`dielectric_constant > 0`), travel time (> 0),
    and ground-truth/pick verification are all present.
    """
    if (
        not ground_truth_verified
        or two_way_travel_time_ns is None
        or dielectric_constant is None
        or two_way_travel_time_ns <= 0
        or dielectric_constant <= 0
    ):
        return None
    depth_m = (SPEED_OF_LIGHT_M_PER_NS * float(two_way_travel_time_ns)) / (2.0 * float(np.sqrt(dielectric_constant)))
    return round(depth_m, 4)


def parse_gpr_csv(csv_bytes: bytes | str) -> pd.DataFrame:
    """Parse GPR trace/profile CSV data (expects numeric columns such as position_m, twtt_ns, amplitude)."""
    text = csv_bytes.decode("utf-8") if isinstance(csv_bytes, bytes) else csv_bytes
    df = pd.read_csv(StringIO(text))
    if df.empty:
        raise ValueError("Uploaded GPR CSV file is empty.")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("GPR CSV must contain at least one numeric signal/trace column.")
    return df


def analyze_gpr_inspection(
    scan_location: str,
    scan_length_m: float | None,
    scan_height_m: float | None,
    inspected_area_m2: float | None = None,
    radargram_source: bytes | str | None = None,
    radargram_filename: str | None = None,
    csv_data: bytes | str | None = None,
    dielectric_constant: float | None = None,
    picked_twtt_ns: float | None = None,
    ground_truth_verified: bool = False,
    affected_area_m2: float | None = None,
    interpreter_assessment: str = "Pending Specialist Interpretation",
    notes: str = "",
    is_demo_data: bool = False,
) -> dict[str, Any]:
    """Process imported GPR scan data/image and build a standardized NDTInspectionRecord."""
    if radargram_source is None and csv_data is None:
        raise ValueError("No GPR scan image or CSV data provided.")

    radargram_image: Image.Image | None = None
    trace_df: pd.DataFrame | None = None
    supporting: dict[str, Any] = {}

    if radargram_source is not None:
        loaded = load_and_validate_image(
            radargram_source,
            filename=radargram_filename or "gpr_radargram.png",
            modality="Other / Unspecified",
        )
        radargram_image = loaded.original_image
        supporting["radargram_dimensions_px"] = [loaded.original_width, loaded.original_height]
        supporting["radargram_format"] = loaded.image_format

    if csv_data is not None:
        trace_df = parse_gpr_csv(csv_data)
        supporting["csv_rows"] = int(len(trace_df))
        supporting["csv_columns"] = list(trace_df.columns)

    area = inspected_area_m2
    if area is None and scan_length_m is not None and scan_height_m is not None and scan_length_m > 0 and scan_height_m > 0:
        area = round(float(scan_length_m) * float(scan_height_m), 4)

    depth_m = estimate_gpr_depth_m(
        two_way_travel_time_ns=picked_twtt_ns,
        dielectric_constant=dielectric_constant,
        ground_truth_verified=ground_truth_verified,
    )

    cal_details = {
        "dielectric_constant_er": dielectric_constant,
        "picked_twtt_ns": picked_twtt_ns,
        "ground_truth_verified": bool(ground_truth_verified),
        "depth_estimation_available": depth_m is not None,
        "formula": "d = (c * t) / (2 * sqrt(er))",
    }
    if depth_m is None:
        cal_details["depth_unavailable_reason"] = (
            "Depth requires calibrated dielectric constant, positive picked TWTT, and ground-truth verification."
        )

    record = NDTInspectionRecord(
        measurement_method="Ground Penetrating Radar (GPR)",
        inspected_area=area,
        length=scan_length_m,
        height=scan_height_m,
        crack_location=scan_location or "Unspecified",
        crack_width=None,  # GPR does not directly measure hairline surface crack width
        crack_depth=depth_m,
        crack_depth_unit="m" if depth_m is not None else None,
        total_affected_area=affected_area_m2,
        severity_assessment=interpreter_assessment,
        calibration_details=cal_details,
        supporting_data=supporting,
        is_demo_data=is_demo_data,
        notes=notes,
    )
    return {"record": record.to_dict(), "radargram_image": radargram_image, "trace_df": trace_df}


def generate_gpr_demo_data() -> dict[str, Any]:
    """Generate clearly labeled synthetic GPR B-scan demo data strictly for UI testing."""
    positions = np.linspace(0.0, 4.0, 41)
    twtt = np.full_like(positions, 4.2) + 0.3 * np.sin(positions * 2.0)
    amp = 0.25 * np.cos(positions * 3.14)
    # Synthetic hyperbolic anomaly near x = 2.0 m
    amp += np.exp(-((positions - 2.0) ** 2) / 0.08) * 0.9
    df = pd.DataFrame({
        "position_m": np.round(positions, 3),
        "twtt_ns": np.round(twtt, 3),
        "reflection_amplitude": np.round(amp, 4),
    })
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    # Also build a clean synthetic B-scan image for visualization testing
    h, w = 120, 240
    xs = np.linspace(0, 4, w)
    ts = np.linspace(0, 12, h)[:, None]
    hyperbola = np.exp(-((ts - (3.5 + 1.4 * ((xs - 2.0) ** 2))) ** 2) / 0.35)
    img_arr = np.clip(128 + 110 * hyperbola * np.cos(ts * 3.5), 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(img_arr, mode="L").save(buf, format="PNG")

    return {
        "is_demo_data": True,
        "label": "DEMO / INTERFACE TEST DATA ONLY — Synthetic GPR B-Scan (Not Real Field Measurement)",
        "csv_bytes": csv_bytes,
        "radargram_bytes": buf.getvalue(),
        "scan_length_m": 4.0,
        "scan_height_m": 0.6,
        "dielectric_constant": 9.0,
        "picked_twtt_ns": 3.5,
        "ground_truth_verified": True,
    }
