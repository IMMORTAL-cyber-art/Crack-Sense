"""Non-Destructive Testing (NDT) modular integration package."""

from src.ndt.acoustic_displacement import analyze_ae_displacement, generate_ae_demo_data, parse_ae_displacement_csv
from src.ndt.fibre_optic import (
    analyze_fibre_optic,
    estimate_crack_width_from_strain_mm,
    generate_fibre_optic_demo_data,
    parse_fibre_optic_csv,
)
from src.ndt.gpr import analyze_gpr_inspection, estimate_gpr_depth_m, generate_gpr_demo_data, parse_gpr_csv
from src.ndt.schema import NDTInspectionRecord
from src.ndt.ultrasonic import (
    analyze_ultrasonic_inspection,
    estimate_upv_crack_depth_mm,
    generate_ultrasonic_demo_data,
    parse_ultrasonic_csv,
)

__all__ = [
    "NDTInspectionRecord",
    "analyze_ae_displacement",
    "analyze_fibre_optic",
    "analyze_gpr_inspection",
    "analyze_ultrasonic_inspection",
    "estimate_crack_width_from_strain_mm",
    "estimate_gpr_depth_m",
    "estimate_upv_crack_depth_mm",
    "generate_ae_demo_data",
    "generate_fibre_optic_demo_data",
    "generate_gpr_demo_data",
    "generate_ultrasonic_demo_data",
    "parse_ae_displacement_csv",
    "parse_fibre_optic_csv",
    "parse_gpr_csv",
    "parse_ultrasonic_csv",
]
