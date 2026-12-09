"""
Distributed Fibre Optic Sensor (DFOS / FBG) NDT module.

Imports distributed strain profiles along fibre position and time.
Provides a foundation for calibrated crack-width estimation by integrating localized
strain excess over calibrated spatial step `dx` when calibration is verified.
"""

from __future__ import annotations

from io import StringIO
from typing import Any

import numpy as np
import pandas as pd

from src.ndt.schema import NDTInspectionRecord


def parse_fibre_optic_csv(csv_bytes: bytes | str) -> pd.DataFrame:
    """Parse distributed fibre-optic strain CSV."""
    text = csv_bytes.decode("utf-8") if isinstance(csv_bytes, bytes) else csv_bytes
    df = pd.read_csv(StringIO(text))
    if df.empty:
        raise ValueError("Uploaded Fibre Optic CSV is empty.")
    required = {"position_m", "strain_microstrain"}
    if not required.issubset(set(df.columns)):
        raise ValueError("Fibre Optic CSV must include 'position_m' and 'strain_microstrain' columns.")
    return df


def estimate_crack_width_from_strain_mm(
    df: pd.DataFrame,
    spatial_step_m: float | None,
    baseline_microstrain: float = 0.0,
    peak_threshold_microstrain: float = 150.0,
    calibrated: bool = False,
) -> float | None:
    """
    Estimate crack opening width (mm) by integrating excess tensile strain over
    calibrated spatial resolution `dx` around the latest/peak profile:
      w_mm = sum((epsilon_i - baseline) * 1e-6 * dx_m) * 1000
    Returns None unless `calibrated=True` and `spatial_step_m > 0`.
    """
    if not calibrated or spatial_step_m is None or spatial_step_m <= 0:
        return None

    subset = df
    if "timestamp" in df.columns and not df["timestamp"].empty:
        latest_ts = df["timestamp"].iloc[-1]
        subset = df[df["timestamp"] == latest_ts]

    strain = pd.to_numeric(subset["strain_microstrain"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    excess = np.maximum(0.0, strain - float(baseline_microstrain))
    mask = strain >= float(peak_threshold_microstrain)
    if not np.any(mask):
        return 0.0
    width_m = float(np.sum(excess[mask] * 1e-6 * float(spatial_step_m)))
    return round(width_m * 1000.0, 4)


def analyze_fibre_optic(
    sensor_location: str,
    fibre_length_m: float | None,
    monitored_height_m: float | None,
    csv_data: bytes | str,
    inspected_area_m2: float | None = None,
    spatial_step_m: float | None = None,
    baseline_microstrain: float = 0.0,
    peak_threshold_microstrain: float = 150.0,
    calibrated: bool = False,
    strain_unit: str = "microstrain",
    severity_assessment: str = "Preliminary Strain Summary",
    notes: str = "",
    is_demo_data: bool = False,
) -> dict[str, Any]:
    """Process distributed fibre-optic strain data and return an NDTInspectionRecord."""
    df = parse_fibre_optic_csv(csv_data)
    strain = pd.to_numeric(df["strain_microstrain"], errors="coerce").dropna()
    pos = pd.to_numeric(df["position_m"], errors="coerce").dropna()

    peak_strain = round(float(strain.max()), 2) if not strain.empty else None
    peak_idx = int(strain.idxmax()) if not strain.empty else None
    peak_pos = round(float(df.loc[peak_idx, "position_m"]), 3) if peak_idx is not None else None

    est_width_mm = estimate_crack_width_from_strain_mm(
        df,
        spatial_step_m=spatial_step_m,
        baseline_microstrain=baseline_microstrain,
        peak_threshold_microstrain=peak_threshold_microstrain,
        calibrated=calibrated,
    )

    eff_length = fibre_length_m
    if eff_length is None and not pos.empty:
        eff_length = round(float(pos.max() - pos.min()), 3)

    area = inspected_area_m2
    if area is None and eff_length is not None and monitored_height_m is not None and eff_length > 0 and monitored_height_m > 0:
        area = round(float(eff_length) * float(monitored_height_m), 4)

    supporting = {
        "row_count": int(len(df)),
        "strain_unit": strain_unit,
        "peak_strain": peak_strain,
        "peak_position_m": peak_pos,
        "has_time_series": "timestamp" in df.columns,
    }
    cal_details = {
        "calibrated": bool(calibrated),
        "spatial_step_m": spatial_step_m,
        "baseline_microstrain": baseline_microstrain,
        "peak_threshold_microstrain": peak_threshold_microstrain,
        "strain_unit": strain_unit,
    }

    record = NDTInspectionRecord(
        measurement_method="Distributed Fibre Optic Sensors (DFOS)",
        inspected_area=area,
        length=eff_length,
        height=monitored_height_m,
        crack_location=f"{sensor_location} (Peak @ {peak_pos} m)" if peak_pos is not None else sensor_location,
        crack_width=est_width_mm,
        crack_width_unit="mm" if est_width_mm is not None else None,
        crack_depth=None,  # Surface/embedded DFOS measures strain/crack opening, not crack depth
        crack_depth_unit=None,
        total_affected_area=None,
        severity_assessment=severity_assessment,
        calibration_details=cal_details,
        supporting_data=supporting,
        is_demo_data=is_demo_data,
        notes=notes,
    )
    return {"record": record.to_dict(), "strain_df": df}


def generate_fibre_optic_demo_data() -> dict[str, Any]:
    """Generate clearly labeled synthetic DFOS strain profile demo data for UI testing."""
    positions = np.linspace(0.0, 10.0, 101)  # 0.1 m step
    rows = []
    for t_idx, ts in enumerate(["2026-01-01T08:00", "2026-01-02T08:00", "2026-01-03T08:00"]):
        scale = 1.0 + 0.25 * t_idx
        strain = 25.0 + scale * 420.0 * np.exp(-((positions - 4.5) ** 2) / 0.08)
        for p, eps in zip(positions, strain):
            rows.append({
                "timestamp": ts,
                "position_m": round(float(p), 2),
                "strain_microstrain": round(float(eps), 2),
            })
    df = pd.DataFrame(rows)
    return {
        "is_demo_data": True,
        "label": "DEMO / INTERFACE TEST DATA ONLY — Synthetic DFOS Strain Profile",
        "csv_bytes": df.to_csv(index=False).encode("utf-8"),
        "spatial_step_m": 0.1,
        "calibrated": True,
    }
