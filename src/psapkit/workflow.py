"""End-to-end PSAP and harmonized PSAP-nephelometer hourly workflows.

Orchestrates standalone L0-to-L2 PSAP processing (:func:`run_psap_workflow`)
and full-outer alignment of PSAP L1.5, Aurora 3000 nephelometer L2, and
meteorology into a unified L2 dataset (:func:`build_integrated_hourly_dataset`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .absorption import (
    BANDS,
    AbsorptionConfig,
    apply_bond1999_correction,
    apply_virkkula2010_correction,
    compute_angstrom_exponents,
    interpolate_scattering_to_psap,
)
from .calibration import FlowCalibrationConfig, process_l1_to_l1_5
from .pipeline import _save, process_raw_to_l1
from .screening import (
    ScreeningConfig,
    _has_nephe_context,
    _select_canonical_l2_columns,
    process_l1_5_to_l2,
)


@dataclass
class WorkflowResult:
    """Container holding intermediate and final tables from :func:`run_psap_workflow`.

    Attributes
    ----------
    l1 : polars.DataFrame
        1-minute raw-parsed L1 PSAP telemetry table.
    l1_5 : polars.DataFrame
        Calibrated L1.5 absorption DataFrame at target resolution.
    l2 : polars.DataFrame
        Screened L2 PSAP DataFrame with QA/QC flags.
    spot_summary : polars.DataFrame
        Per-``spot_id`` summary of start/end timestamps, minute counts, and
        initial/final green transmittance (``tr_recomputed_green``).
    """

    l1: pl.DataFrame
    l1_5: pl.DataFrame
    l2: pl.DataFrame
    spot_summary: pl.DataFrame


def _spot_summary(df: pl.DataFrame) -> pl.DataFrame:
    if "spot_id" not in df.columns:
        return pl.DataFrame()
    aggs = [pl.col("timestamp").min().alias("start_time"), pl.col("timestamp").max().alias("end_time"), pl.len().alias("n_minutes")]
    if "tr_recomputed_green" in df.columns:
        aggs.extend([pl.col("tr_recomputed_green").drop_nulls().first().alias("tr_start_green"), pl.col("tr_recomputed_green").drop_nulls().last().alias("tr_end_green")])
    return df.group_by("spot_id").agg(aggs).sort("spot_id")


def _normalize_timestamp(df: pl.DataFrame, target_dtype: pl.DataType | None = None) -> pl.DataFrame:
    out = df
    if "timestamp" not in out.columns and "date_time" in out.columns:
        out = out.rename({"date_time": "timestamp"})
    if "timestamp" not in out.columns:
        raise ValueError("Input DataFrame requires timestamp or date_time column")
    if target_dtype is None:
        return out
    src_dtype = out.schema["timestamp"]
    if src_dtype == target_dtype:
        return out
    src_tz = src_dtype.time_zone if isinstance(src_dtype, pl.Datetime) else None
    dst_tz = target_dtype.time_zone if isinstance(target_dtype, pl.Datetime) else None
    if src_tz is None and dst_tz is not None:
        return out.with_columns(pl.col("timestamp").dt.replace_time_zone(dst_tz).cast(target_dtype))
    if src_tz is not None and dst_tz is None:
        return out.with_columns(pl.col("timestamp").dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(target_dtype))
    return out.with_columns(pl.col("timestamp").cast(target_dtype))


def build_integrated_hourly_dataset(
    psap_df: pl.DataFrame | None = None,
    nephe_df: pl.DataFrame | None = None,
    meteo_df: pl.DataFrame | None = None,
    absorption_config: AbsorptionConfig | None = None,
    screening_config: ScreeningConfig | None = None,
    clamp_sae: tuple[float, float] = (0.0, 2.0),
    default_sae: float = 1.3,
    output_path: str | Path | None = None,
) -> pl.DataFrame:
    """Align hourly PSAP L1.5, Aurora 3000 L2, and meteorology into joint L2 data.

    Performs a full-outer join on UTC timestamps across PSAP and nephelometer
    series, preserves raw Aurora RH (``aurora_rh`` in %) and calibration-check
    counts, interpolates nephelometer scattering (450/525/635 nm) to PSAP
    wavelengths (467/530/660 nm), applies Bond et al. (1999) and Virkkula
    (2010) corrections, derives SSA/SAE/AAE intensive parameters, applies
    decoupled QA/QC screening flags, and formats output columns canonically.

    Parameters
    ----------
    psap_df : polars.DataFrame or None, optional
        Hourly PSAP L1.5 DataFrame (absorption coefficients in Mm^-1, flow in
        L/min).
    nephe_df : polars.DataFrame or None, optional
        Hourly Aurora 3000 L2 DataFrame (``SCA*_L2``/``BSC*_L2`` in Mm^-1,
        ``RH_mean`` in %, check row counts).
    meteo_df : polars.DataFrame or None, optional
        Hourly meteorology DataFrame with wind speed (m/s), wind direction
        (deg), temperature (deg C or K), and pressure (hPa).
    absorption_config : AbsorptionConfig or None, optional
        Parameters controlling Bond (1999) and Virkkula (2010) corrections.
    screening_config : ScreeningConfig or None, optional
        QA/QC thresholds, separate PSAP/nephelometer blacklists, and hex packing
        controls.
    clamp_sae : tuple of (float, float), optional
        Bounds ``(min_sae, max_sae)`` applied during scattering wavelength
        interpolation.
    default_sae : float, optional
        Fallback Scattering Angstrom Exponent when multi-band pairs are missing.
    output_path : str, pathlib.Path, or None, optional
        Destination ``.parquet`` or ``.csv`` path for persisting the integrated
        L2 DataFrame.

    Returns
    -------
    polars.DataFrame
        Canonically ordered hourly integrated aerosol optical L2 DataFrame.
    """
    if psap_df is None and nephe_df is None:
        raise ValueError("At least one of psap_df or nephe_df must be provided")

    abs_cfg = absorption_config or AbsorptionConfig()
    scr_cfg = screening_config or ScreeningConfig()

    if psap_df is not None and nephe_df is not None:
        left = _normalize_timestamp(psap_df)
        target_ts_dtype = left.schema["timestamp"]
        right = _normalize_timestamp(nephe_df, target_ts_dtype)
        # Preserve raw Aurora RH untouched by optical sanity masks.
        rh_src = next((c for c in ("aurora_rh", "RH_mean", "RH") if c in right.columns), None)
        if rh_src is not None:
            right = right.with_columns(pl.col(rh_src).cast(pl.Float64).fill_nan(None).alias("aurora_rh"))
        overlap = [c for c in right.columns if c != "timestamp" and c in left.columns]
        if overlap:
            right = right.drop(overlap)
        df = left.join(right, on="timestamp", how="full", coalesce=True).sort("timestamp")
    elif psap_df is not None:
        df = _normalize_timestamp(psap_df).sort("timestamp")
    else:
        assert nephe_df is not None
        df = _normalize_timestamp(nephe_df).sort("timestamp")
        rh_src = next((c for c in ("aurora_rh", "RH_mean", "RH") if c in df.columns), None)
        if rh_src is not None:
            df = df.with_columns(pl.col(rh_src).cast(pl.Float64).fill_nan(None).alias("aurora_rh"))

    if "flow_lpm_q_corrected" not in df.columns:
        flow_fallback = [pl.col(c).cast(pl.Float64) for c in ("q_corrected", "flow_lpm") if c in df.columns]
        if flow_fallback:
            df = df.with_columns(pl.coalesce(flow_fallback).alias("flow_lpm_q_corrected"))

    df = interpolate_scattering_to_psap(df, clamp_sae=clamp_sae, default_sae=default_sae)
    df = apply_bond1999_correction(df, config=abs_cfg)
    df = apply_virkkula2010_correction(df, config=abs_cfg)
    df = compute_angstrom_exponents(df)

    meteo_aligned = _normalize_timestamp(meteo_df, df.schema["timestamp"]) if meteo_df is not None else None
    df = process_l1_5_to_l2(df, meteo_df=meteo_aligned, config=scr_cfg)

    has_nephe_ctx = _has_nephe_context(df, scr_cfg)
    result = _select_canonical_l2_columns(df, scr_cfg, has_nephe_ctx=has_nephe_ctx)
    _save(result, output_path)
    return result


def run_psap_workflow(raw_input, meteo_df: pl.DataFrame | None = None,
                      absorption_config: AbsorptionConfig | None = None,
                      flow_config: FlowCalibrationConfig | None = None,
                      screening_config: ScreeningConfig | None = None,
                      output_dir: str | Path | None = None,
                      save_intermediates: bool = False,
                      file_format: str = "parquet",
                      resolution: str = "1h",
                      spot_area_mm2: float | None = None) -> WorkflowResult:
    """Execute standalone PSAP L0-to-L2 processing end-to-end.

    Chains :func:`process_raw_to_l1`, :func:`process_l1_to_l1_5`, and
    :func:`process_l1_5_to_l2`, optionally saving each stage to ``output_dir``.

    Parameters
    ----------
    raw_input : str, pathlib.Path, IO[str], or IO[bytes]
        Single PSAP raw file, directory tree, or readable file-like object.
    meteo_df : polars.DataFrame or None, optional
        Optional meteorology DataFrame for wind-contamination screening.
    absorption_config : AbsorptionConfig or None, optional
        Spot area and loading-correction parameters.
    flow_config : FlowCalibrationConfig or None, optional
        Flow calibration configuration; defaults to disabled when ``None``.
    screening_config : ScreeningConfig or None, optional
        QA/QC screening thresholds and blacklist configuration.
    output_dir : str, pathlib.Path, or None, optional
        Directory for exporting stage files when ``save_intermediates=True``.
    save_intermediates : bool, optional
        Persist ``l1``, ``l1_5``, and ``l2`` tables to disk.
    file_format : {'parquet', 'csv'}, optional
        Output format used when exporting stage artifacts.
    resolution : {'1h', '1m'}, optional
        Temporal averaging interval for absorption inversion (default ``'1h'``).
    spot_area_mm2 : float or None, optional
        Spot area override in mm^2 when ``absorption_config`` is ``None``.

    Returns
    -------
    WorkflowResult
        Dataclass containing ``l1``, ``l1_5``, ``l2``, and ``spot_summary``.
    """
    if file_format not in {"parquet", "csv"}:
        raise ValueError("file_format must be 'parquet' or 'csv'")
    out = Path(output_dir) if output_dir is not None else None

    def output(name: str):
        return out / f"{name}.{file_format}" if save_intermediates and out is not None else None

    l1 = process_raw_to_l1(raw_input, output_path=output("l1"))
    resolved_flow = flow_config if flow_config is not None else FlowCalibrationConfig.disabled()
    l1_5 = process_l1_to_l1_5(
        l1,
        absorption_config=absorption_config,
        flow_config=resolved_flow,
        output_path=output("l1_5"),
        resolution=resolution,
        spot_area_mm2=spot_area_mm2,
    )
    l2 = process_l1_5_to_l2(
        l1_5,
        meteo_df=meteo_df,
        config=screening_config,
        output_path=output("l2"),
    )
    return WorkflowResult(l1=l1, l1_5=l1_5, l2=l2, spot_summary=_spot_summary(l1_5))
