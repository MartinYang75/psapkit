"""End-to-end PSAP and integrated PSAP+Nephelometer workflows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .absorption import (
    BANDS,
    AbsorptionConfig,
    apply_bond1999_correction,
    apply_virkkula2010_correction,
    interpolate_scattering_to_psap,
)
from .calibration import FlowCalibrationConfig, process_l1_to_l1_5
from .pipeline import _save, process_raw_to_l1
from .screening import (
    TRANSIENT_DIAGNOSTIC_COLS,
    ScreeningConfig,
    process_l1_5_to_l2,
)


@dataclass
class WorkflowResult:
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
    """Align hourly PSAP L1.5, Aurora L2 1h, and meteo 1h into a clean integrated L2 product."""
    if psap_df is None and nephe_df is None:
        raise ValueError("At least one of psap_df or nephe_df must be provided")

    abs_cfg = absorption_config or AbsorptionConfig()
    scr_cfg = screening_config or ScreeningConfig()

    if psap_df is not None and nephe_df is not None:
        left = _normalize_timestamp(psap_df)
        target_ts_dtype = left.schema["timestamp"]
        right = _normalize_timestamp(nephe_df, target_ts_dtype)
        overlap = [c for c in right.columns if c != "timestamp" and c in left.columns]
        if overlap:
            right = right.drop(overlap)
        df = left.join(right, on="timestamp", how="full", coalesce=True).sort("timestamp")
    elif psap_df is not None:
        df = _normalize_timestamp(psap_df).sort("timestamp")
    else:
        assert nephe_df is not None
        df = _normalize_timestamp(nephe_df).sort("timestamp")

    if "flow_lpm_q_corrected" not in df.columns:
        flow_fallback = [pl.col(c).cast(pl.Float64) for c in ("q_corrected", "flow_lpm") if c in df.columns]
        if flow_fallback:
            df = df.with_columns(pl.coalesce(flow_fallback).alias("flow_lpm_q_corrected"))

    df = interpolate_scattering_to_psap(df, clamp_sae=clamp_sae, default_sae=default_sae)
    df = apply_bond1999_correction(df, config=abs_cfg)
    df = apply_virkkula2010_correction(df, config=abs_cfg)

    meteo_aligned = _normalize_timestamp(meteo_df, df.schema["timestamp"]) if meteo_df is not None else None
    df = process_l1_5_to_l2(df, meteo_df=meteo_aligned, config=scr_cfg)

    ordered_cols: list[str] = [
        "timestamp",
        "spot_id",
        "flow_lpm_q_corrected",
        *[f"tr_recomputed_{b}" for b in BANDS],
        *[f"sigma_0_{b}_q_corrected" for b in BANDS],
        *[f"sigma_0_q_corrected_{b}" for b in BANDS],
        *[f"sigma_0_{b}" for b in BANDS],
        *[f"sigma_b1999_nsc_{b}" for b in BANDS],
        *[f"sigma_b1999_{b}" for b in BANDS],
        *[f"sigma_v2010_{b}" for b in BANDS],
        "sca_450", "sca_525", "sca_635",
        "bsc_450", "bsc_525", "bsc_635",
        "sca_467", "sca_530", "sca_660",
        *[f"ssa_b1999_{b}" for b in BANDS],
        *[f"ssa_v2010_{b}" for b in BANDS],
        "ws", "wd", "temp", "pressure",
        "flag_has_psap", "flag_has_nephe", "flag_has_meteo",
        "flag_low_flow", "flag_tr_low", "flag_spike_10m",
        "flag_wd_contam_1m", "flag_wd_contam_1h", "flag_wd_contam",
        "flag_ws_low", "flag_wind_contam",
        "flag_psap_blacklist", "flag_nephe_blacklist",
        "flag_rapid_transient", "flag_bsc_gt_sca", "flag_rayleigh_leak",
        "flag_clean_psap", "flag_clean_nephe", "flag_clean_joint",
        "qc_flags_hex",
    ]
    if scr_cfg.include_transient_diagnostics:
        ordered_cols.extend(TRANSIENT_DIAGNOSTIC_COLS)

    final_cols = [c for c in ordered_cols if c in df.columns]
    result = df.select(final_cols)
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
    """Process raw telemetry to L2, optionally exporting every stage."""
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
