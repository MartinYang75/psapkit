"""Top-level public API for PSAP, Aurora 3000, and meteorology processing.

Exports decoders, ingestion pipelines, absorption/scattering corrections,
flow calibrations, automated QA/QC screening, and joint dataset builders.
"""
from .decoder import decode_psap_hex, validate_decoded
from .pipeline import parse_raw_file, process_raw_to_l1
from .absorption import (
    AbsorptionConfig,
    VIRKKULA2010_PARAMS,
    apply_bond1999_correction,
    apply_virkkula2010_correction,
    compute_angstrom_exponents,
    compute_psap_absorption,
    interpolate_scattering_to_psap,
    process_l1_to_l1_5,
)
from .calibration import FlowCalibrationConfig, FlowSegment, apply_flow_calibration
from .meteo import aggregate_meteo_hourly, compute_uv_wind
from .screening import (
    CANONICAL_FLAG_BITS,
    ScreeningConfig,
    decode_flags_hex,
    detect_rapid_transients,
    encode_flags_hex,
    process_l1_5_to_l2,
)
from .workflow import WorkflowResult, build_integrated_hourly_dataset, run_psap_workflow
from .nephe import (
    NepheConfig,
    NepheWorkflowResult,
    process_aurora_l0_to_l1,
    process_aurora_l1_to_l2,
    run_aurora_workflow,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "decode_psap_hex",
    "parse_raw_file",
    "process_raw_to_l1",
    "compute_psap_absorption",
    "interpolate_scattering_to_psap",
    "apply_bond1999_correction",
    "apply_virkkula2010_correction",
    "compute_angstrom_exponents",
    "process_l1_to_l1_5",
    "apply_flow_calibration",
    "process_l1_5_to_l2",
    "detect_rapid_transients",
    "encode_flags_hex",
    "decode_flags_hex",
    "compute_uv_wind",
    "aggregate_meteo_hourly",
    "run_psap_workflow",
    "build_integrated_hourly_dataset",
    "VIRKKULA2010_PARAMS",
    "CANONICAL_FLAG_BITS",
    "FlowCalibrationConfig",
    "AbsorptionConfig",
    "ScreeningConfig",
    "FlowSegment",
    "WorkflowResult",
    "validate_decoded",
    "NepheConfig",
    "NepheWorkflowResult",
    "process_aurora_l0_to_l1",
    "process_aurora_l1_to_l2",
    "run_aurora_workflow",
]
