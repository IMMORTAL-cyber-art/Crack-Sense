"""
Transparent, threshold-driven preventive maintenance assessment for Crack Sense.

Uses configurable thresholds in config/settings.json (`maintenance_thresholds`).
All outputs are strictly labeled as preliminary AI-assisted assessments requiring
review and verification by a qualified structural engineer. Does not claim to
certify structural safety or cite fabricated engineering codes.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from src.config import load_settings


DISCLAIMER = (
    "PRELIMINARY AI-ASSISTED ASSESSMENT: Generated from surface image analysis and configurable "
    "project thresholds for inspection-support only. It does NOT certify structural safety and "
    "must be reviewed by a qualified structural engineer."
)


def _classify_calibrated_severity(max_width_mm: float, thresholds: dict[str, Any]) -> tuple[str, str]:
    w_cfg = thresholds["calibrated_width_mm"]
    if max_width_mm <= float(w_cfg["low_max"]):
        return "Low / Minor", f"Calibrated max width ({max_width_mm:.2f} mm) <= {w_cfg['low_max']} mm threshold."
    if max_width_mm <= float(w_cfg["moderate_max"]):
        return "Moderate", f"Calibrated max width ({max_width_mm:.2f} mm) between {w_cfg['low_max']} and {w_cfg['moderate_max']} mm."
    if max_width_mm <= float(w_cfg["high_max"]):
        return "High", f"Calibrated max width ({max_width_mm:.2f} mm) between {w_cfg['moderate_max']} and {w_cfg['high_max']} mm."
    return "Critical / Rapid Progression", f"Calibrated max width ({max_width_mm:.2f} mm) exceeds {w_cfg['high_max']} mm threshold."


def _classify_uncalibrated_severity(area_ratio_pct: float, thresholds: dict[str, Any]) -> tuple[str, str]:
    a_cfg = thresholds["uncalibrated_area_ratio_percent"]
    if area_ratio_pct <= float(a_cfg["low_max"]):
        return "Low / Minor", f"Uncalibrated crack area ratio ({area_ratio_pct:.2f}%) <= {a_cfg['low_max']}% threshold."
    if area_ratio_pct <= float(a_cfg["moderate_max"]):
        return "Moderate", f"Uncalibrated crack area ratio ({area_ratio_pct:.2f}%) between {a_cfg['low_max']}% and {a_cfg['moderate_max']}%."
    if area_ratio_pct <= float(a_cfg["high_max"]):
        return "High", f"Uncalibrated crack area ratio ({area_ratio_pct:.2f}%) between {a_cfg['moderate_max']}% and {a_cfg['high_max']}%."
    return "Critical / Rapid Progression", f"Uncalibrated crack area ratio ({area_ratio_pct:.2f}%) exceeds {a_cfg['high_max']}% threshold."


def assess_preventive_maintenance(
    measurements: dict[str, Any],
    inspection_history: list[dict[str, Any]] | None = None,
    comparison: dict[str, Any] | None = None,
    maintenance_history: list[dict[str, Any]] | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate a preliminary condition assessment from current measurements,
    optional progression comparison, and inspection/maintenance history.
    """
    cfg = settings or load_settings()
    thresholds = cfg["maintenance_thresholds"]
    intervals = thresholds["inspection_intervals_days"]
    growth_cfg = thresholds["progression_growth_percent"]

    crack_detected = bool(measurements.get("crack_detected", False))
    calibrated = bool(measurements.get("calibrated", False))
    risk_indicators: list[str] = []
    observed_changes: list[str] = []
    actions: list[str] = []
    threshold_basis: list[str] = []

    if not crack_detected:
        condition = "No Crack Detected"
        threshold_basis.append("Predicted segmentation mask shows no crack pixels above minimum detection threshold.")
        actions.append("Continue routine visual inspection schedule.")
    elif calibrated and measurements.get("max_crack_width_mm") is not None:
        condition, basis = _classify_calibrated_severity(float(measurements["max_crack_width_mm"]), thresholds)
        threshold_basis.append(basis)
    else:
        condition, basis = _classify_uncalibrated_severity(
            float(measurements.get("crack_area_ratio_percent", 0.0)), thresholds
        )
        threshold_basis.append(basis)
        risk_indicators.append("Scale calibration missing: severity estimated using relative pixel area ratio only; calibrate with a physical reference dimension for mm-based evaluation.")

    # Evaluate progression if comparison exists and was not blocked
    escalated = False
    if comparison is not None:
        if comparison.get("comparison_blocked_pending_confirmation"):
            observed_changes.append("Progression comparison skipped pending manual confirmation of image alignment.")
            risk_indicators.append("Visual alignment between previous and current images could not be automatically verified.")
        elif comparison.get("deltas_px"):
            dpx = comparison["deltas_px"]
            area_pct = dpx.get("area_change_percent")
            len_pct = dpx.get("length_change_percent")
            observed_changes.append(
                f"Pixel area change: {dpx['area_change_px']:+.1f} px"
                + (f" ({area_pct:+.1f}%)" if area_pct is not None else "")
                + f"; length change: {dpx['length_change_px']:+.1f} px"
                + (f" ({len_pct:+.1f}%)" if len_pct is not None else "")
                + f"; avg width change: {dpx['avg_width_change_px']:+.2f} px."
            )
            if comparison.get("deltas_mm"):
                dmm = comparison["deltas_mm"]
                observed_changes.append(
                    f"Calibrated changes: area {dmm['area_change_mm2']:+.2f} mm^2, "
                    f"length {dmm['length_change_mm']:+.2f} mm, avg width {dmm['avg_width_change_mm']:+.3f} mm."
                )

            max_growth = max(
                float(area_pct) if area_pct is not None else 0.0,
                float(len_pct) if len_pct is not None else 0.0,
            )
            if max_growth > float(growth_cfg["watch_max"]):
                escalated = True
                condition = "Critical / Rapid Progression"
                risk_indicators.append(
                    f"Observed crack growth ({max_growth:.1f}%) exceeds {growth_cfg['watch_max']}% rapid-progression threshold."
                )
            elif max_growth > float(growth_cfg["stable_max"]):
                risk_indicators.append(
                    f"Moderate crack growth ({max_growth:.1f}%) exceeds {growth_cfg['stable_max']}% stability threshold."
                )

    if not observed_changes:
        hist_count = len(inspection_history or [])
        if hist_count <= 1:
            observed_changes.append("Baseline inspection recorded; no prior inspection available for progression comparison.")
        else:
            observed_changes.append(f"{hist_count} inspections on record; select two inspections to compare progression.")

    if crack_detected:
        crack_count = int(measurements.get("crack_count", 0))
        if crack_count > 3:
            risk_indicators.append(f"Multiple distinct crack segments detected ({crack_count} components), indicating distributed surface cracking.")
        risk_indicators.append("Subsurface crack depth is unavailable from surface imagery; consider calibrated NDT (UPV/GPR) if structural depth assessment is needed.")

    if condition == "Low / Minor":
        actions.extend([
            "Log baseline crack geometry and photograph with a physical reference scale next visit.",
            "Monitor for moisture ingress, efflorescence, or widening during routine checks.",
        ])
    elif condition == "Moderate":
        actions.extend([
            "Schedule closer visual inspection with physical crack-width gauge verification.",
            "Consider crack-opening displacement monitoring or surface sealing evaluation by an engineer.",
        ])
    elif condition == "High":
        actions.extend([
            "Prioritize qualified structural engineer review and physical verification of crack width.",
            "Evaluate targeted NDT (Ultrasonic Pulse Velocity / GPR) to assess internal crack depth and concrete integrity.",
        ])
    elif condition == "Critical / Rapid Progression":
        actions.extend([
            "Escalate promptly for qualified structural engineering inspection.",
            "Perform physical verification, load/moisture cause investigation, and calibrated NDT testing (UPV, GPR, or AE/FO monitoring).",
        ])

    interval_days = int(intervals.get(condition, 90))
    next_due = (datetime.now() + timedelta(days=interval_days)).strftime("%Y-%m-%d")

    return {
        "assessment_label": "Preliminary AI-Assisted Assessment (Not Structural Certification)",
        "disclaimer": DISCLAIMER,
        "current_condition": condition,
        "escalated_by_progression": escalated,
        "threshold_basis": threshold_basis,
        "thresholds_used": thresholds,
        "observed_changes": observed_changes,
        "risk_indicators": risk_indicators,
        "suggested_inspection_interval_days": interval_days,
        "suggested_next_inspection_date": next_due,
        "recommended_follow_up_actions": actions,
        "inspection_history_count": len(inspection_history or []),
        "maintenance_history": maintenance_history or [],
    }
