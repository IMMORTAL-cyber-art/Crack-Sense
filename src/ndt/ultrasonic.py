"""
Ultrasonic Pulse Velocity (UPV) / Ultrasonic Testing NDT module.

Supports importing ultrasonic scan images and signal/transit-time CSV files.
Does NOT automatically interpret arbitrary signal plots as confirmed cracks.
"""

from __future__ import annotations

from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.imaging.loader import load_and_validate_image
from src.ndt.schema import NDTInspectionRecord


def parse_ultrasonic_csv(csv_bytes: bytes | str) -> pd.DataFrame:
    """Parse ultrasonic signal or UPV reading CSV data."""
    text = csv_bytes.decode("utf-8") if isinstance(csv_bytes, bytes) else csv_bytes
    df = pd.read_csv(StringIO(text))
    if df.empty:
        raise ValueError("Uploaded Ultrasonic CSV file is empty.")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("Ultrasonic CSV must contain numeric waveform or transit-time columns.")
    return df


def estimate_upv_crack_depth_mm(
    transducer_spacing_mm: float | None,
    sound_transit_time_us: float | None,
    crack_transit_time_us: float | None,
    calibrated: bool = False,
) -> tuple[float | None, float | None]:
    """
    Compute pulse velocity V (m/s) and indirect surface crack depth Tc (mm):
      Tc = (L / 2) * sqrt((t_crack / t_sound)^2 - 1)
    Only computed when calibrated spacing and valid baseline/crack transit times exist.
    """
    velocity_m_s: float | None = None
    if transducer_spacing_mm and sound_transit_time_us and transducer_spacing_mm > 0 and sound_transit_time_us > 0:
        # mm / us == km/s == 1000 m/s
        velocity_m_s = round((float(transducer_spacing_mm) / float(sound_transit_time_us)) * 1000.0, 2)

    if (
        not calibrated
        or transducer_spacing_mm is None
        or sound_transit_time_us is None
        or crack_transit_time_us is None
        or transducer_spacing_mm <= 0
        or sound_transit_time_us <= 0
        or crack_transit_time_us <= sound_transit_time_us
    ):
        return velocity_m_s, None

    ratio_sq = (float(crack_transit_time_us) / float(sound_transit_time_us)) ** 2
    depth_mm = (float(transducer_spacing_mm) / 2.0) * float(np.sqrt(max(0.0, ratio_sq - 1.0)))
    return velocity_m_s, round(depth_mm, 2)


def analyze_ultrasonic_inspection(
    scan_location: str,
    scan_length_m: float | None,
    scan_height_m: float | None,
    inspected_area_m2: float | None = None,
    scan_image_source: bytes | str | None = None,
    scan_image_filename: str | None = None,
    signal_csv: bytes | str | None = None,
    transducer_spacing_mm: float | None = None,
    sound_transit_time_us: float | None = None,
    crack_transit_time_us: float | None = None,
    calibrated: bool = False,
    affected_area_m2: float | None = None,
    specialist_interpretation: str = "Requires Specialist Interpretation (No Automatic Crack Claim)",
    notes: str = "",
    is_demo_data: bool = False,
) -> dict[str, Any]:
    """Process ultrasonic scan/signal data into a standardized NDTInspectionRecord."""
    if scan_image_source is None and signal_csv is None:
        raise ValueError("No ultrasonic scan image or signal CSV data provided.")

    scan_img: Image.Image | None = None
    signal_df: pd.DataFrame | None = None
    supporting: dict[str, Any] = {}

    if scan_image_source is not None:
        loaded = load_and_validate_image(
            scan_image_source,
            filename=scan_image_filename or "ultrasonic_scan.png",
            modality="Other / Unspecified",
        )
        scan_img = loaded.original_image
        supporting["scan_image_dimensions_px"] = [loaded.original_width, loaded.original_height]

    if signal_csv is not None:
        signal_df = parse_ultrasonic_csv(signal_csv)
        supporting["signal_samples"] = int(len(signal_df))
        supporting["signal_columns"] = list(signal_df.columns)

    velocity_m_s, depth_mm = estimate_upv_crack_depth_mm(
        transducer_spacing_mm=transducer_spacing_mm,
        sound_transit_time_us=sound_transit_time_us,
        crack_transit_time_us=crack_transit_time_us,
        calibrated=calibrated,
    )
    if velocity_m_s is not None:
        supporting["pulse_velocity_m_per_s"] = velocity_m_s

    area = inspected_area_m2
    if area is None and scan_length_m is not None and scan_height_m is not None and scan_length_m > 0 and scan_height_m > 0:
        area = round(float(scan_length_m) * float(scan_height_m), 4)

    cal_details = {
        "calibrated": bool(calibrated),
        "transducer_spacing_mm": transducer_spacing_mm,
        "sound_concrete_transit_time_us": sound_transit_time_us,
        "across_crack_transit_time_us": crack_transit_time_us,
        "pulse_velocity_m_per_s": velocity_m_s,
        "auto_crack_interpretation_enabled": False,
    }

    record = NDTInspectionRecord(
        measurement_method="Ultrasonic Testing (UPV / Pulse Echo)",
        inspected_area=area,
        length=scan_length_m,
        height=scan_height_m,
        crack_location=scan_location or "Unspecified",
        crack_width=None,
        crack_depth=depth_mm,
        crack_depth_unit="mm" if depth_mm is not None else None,
        total_affected_area=affected_area_m2,
        severity_assessment=specialist_interpretation,
        calibration_details=cal_details,
        supporting_data=supporting,
        is_demo_data=is_demo_data,
        notes=notes,
    )
    return {"record": record.to_dict(), "scan_image": scan_img, "signal_df": signal_df}


def generate_ultrasonic_demo_data() -> dict[str, Any]:
    """Generate clearly labeled synthetic ultrasonic waveform demo data for UI testing."""
    t_us = np.linspace(0.0, 120.0, 121)
    pulse = np.exp(-((t_us - 42.0) ** 2) / 18.0) * np.sin((t_us - 42.0) * 1.4)
    delayed = 0.65 * np.exp(-((t_us - 68.0) ** 2) / 22.0) * np.sin((t_us - 68.0) * 1.2)
    df = pd.DataFrame({
        "time_us": np.round(t_us, 2),
        "baseline_amplitude": np.round(pulse, 4),
        "test_zone_amplitude": np.round(delayed, 4),
    })
    return {
        "is_demo_data": True,
        "label": "DEMO / INTERFACE TEST DATA ONLY — Synthetic Ultrasonic Signal (Not Real Field Measurement)",
        "csv_bytes": df.to_csv(index=False).encode("utf-8"),
        "transducer_spacing_mm": 200.0,
        "sound_transit_time_us": 42.0,
        "crack_transit_time_us": 68.0,
        "calibrated": True,
    }
