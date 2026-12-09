"""
Unified NDT inspection record schema shared across GPR, Ultrasonic, Acoustic Emission,
and Fibre Optic modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class NDTInspectionRecord:
    """Consistent inspection record for any non-destructive testing (NDT) method."""

    measurement_method: str
    inspected_area: float | None
    length: float | None
    height: float | None
    crack_location: str
    crack_width: float | None
    crack_depth: float | None
    total_affected_area: float | None
    severity_assessment: str
    calibration_details: dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    supporting_data: dict[str, Any] = field(default_factory=dict)
    area_unit: str = "m^2"
    dimension_unit: str = "m"
    crack_width_unit: str | None = None
    crack_depth_unit: str | None = None
    is_demo_data: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
