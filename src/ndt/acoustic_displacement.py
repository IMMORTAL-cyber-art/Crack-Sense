"""
Acoustic Emission (AE) & Displacement Sensor NDT module.

Imports time-series AE events and crack-opening displacement (LVDT / crackmeter)
data. Explicitly does NOT claim that acoustic emission directly measures crack depth.
"""

from __future__ import annotations

from io import StringIO
from typing import Any

import numpy as np
import pandas as pd

from src.ndt.schema import NDTInspectionRecord


def parse_ae_displacement_csv(csv_bytes: bytes | str) -> pd.DataFrame:
    """Parse AE + displacement time-series CSV."""
    text = csv_bytes.decode("utf-8") if isinstance(csv_bytes, bytes) else csv_bytes
    df = pd.read_csv(StringIO(text))
    if df.empty:
        raise ValueError("Uploaded Acoustic Emission / Displacement CSV is empty.")
    required_any = {"timestamp", "ae_hits", "displacement_mm", "ae_energy"}
    if not (set(df.columns) & required_any):
        raise ValueError(
            "CSV must include at least one recognized column: timestamp, ae_hits, ae_energy, displacement_mm."
        )
    return df


def analyze_ae_displacement(
    sensor_location: str,
    monitored_length_m: float | None,
    monitored_height_m: float | None,
    csv_data: bytes | str,
    inspected_area_m2: float | None = None,
    calibration_details: dict[str, Any] | None = None,
    severity_assessment: str = "Preliminary Monitoring Summary",
    notes: str = "",
    is_demo_data: bool = False,
) -> dict[str, Any]:
    """Summarize AE event activity and crack-opening displacement time-series."""
    df = parse_ae_displacement_csv(csv_data)
    supporting: dict[str, Any] = {"row_count": int(len(df)), "columns": list(df.columns)}

    if "ae_hits" in df.columns:
        hits = pd.to_numeric(df["ae_hits"], errors="coerce").dropna()
        supporting["total_ae_hits"] = int(hits.sum())
        supporting["peak_ae_hits_per_interval"] = float(hits.max()) if not hits.empty else 0.0

    if "ae_energy" in df.columns:
        energy = pd.to_numeric(df["ae_energy"], errors="coerce").dropna()
        supporting["cumulative_ae_energy"] = round(float(energy.sum()), 3)

    net_disp_mm: float | None = None
    max_disp_mm: float | None = None
    if "displacement_mm" in df.columns:
        disp = pd.to_numeric(df["displacement_mm"], errors="coerce").dropna()
        if not disp.empty:
            max_disp_mm = round(float(disp.max()), 4)
            net_disp_mm = round(float(disp.iloc[-1] - disp.iloc[0]), 4)
            supporting["max_displacement_mm"] = max_disp_mm
            supporting["net_displacement_change_mm"] = net_disp_mm

    area = inspected_area_m2
    if area is None and monitored_length_m is not None and monitored_height_m is not None and monitored_length_m > 0 and monitored_height_m > 0:
        area = round(float(monitored_length_m) * float(monitored_height_m), 4)

    cal = dict(calibration_details or {})
    cal.setdefault("crack_depth_supported", False)
    cal["note"] = "Acoustic emission monitors active stress-wave release and movement, NOT direct crack depth."

    record = NDTInspectionRecord(
        measurement_method="Acoustic Emission & Displacement Sensors",
        inspected_area=area,
        length=monitored_length_m,
        height=monitored_height_m,
        crack_location=sensor_location or "Unspecified",
        crack_width=max_disp_mm,
        crack_width_unit="mm" if max_disp_mm is not None else None,
        crack_depth=None,  # AE does NOT directly measure crack depth
        crack_depth_unit=None,
        total_affected_area=None,
        severity_assessment=severity_assessment,
        calibration_details=cal,
        supporting_data=supporting,
        is_demo_data=is_demo_data,
        notes=notes,
    )
    return {"record": record.to_dict(), "timeseries_df": df}


def generate_ae_demo_data() -> dict[str, Any]:
    """Generate clearly labeled synthetic AE + LVDT displacement demo data for UI testing."""
    timestamps = pd.date_range("2026-01-01", periods=24, freq="h")
    rng = np.random.default_rng(12)
    hits = rng.integers(1, 14, size=24)
    hits[15:19] += 25  # simulated transient loading burst
    disp = np.linspace(0.12, 0.21, 24) + rng.normal(0.0, 0.005, size=24)
    df = pd.DataFrame({
        "timestamp": [t.isoformat(timespec="minutes") for t in timestamps],
        "sensor_id": ["AE-CH1"] * 24,
        "ae_hits": hits,
        "ae_energy": np.round(hits * 1.45, 2),
        "displacement_mm": np.round(disp, 4),
    })
    return {
        "is_demo_data": True,
        "label": "DEMO / INTERFACE TEST DATA ONLY — Synthetic AE & Displacement Time-Series",
        "csv_bytes": df.to_csv(index=False).encode("utf-8"),
    }
