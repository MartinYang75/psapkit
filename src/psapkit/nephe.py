"""Aurora 3000 nephelometer zero/span calibration, L1 baseline subtraction, and L2 truncation.

Implements hardware state decoding, time-trimmed Zero Check QC and segmented
regime baseline subtraction, STP-normalized (273.15 K, 1013.25 hPa) Span Check
verification (CO2 / FM200) with piecewise epoch gain corrections, hourly/minute
resampling, and Muller et al. (2011) ``no_cut`` truncation correction.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import datetime as dt
import gc
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import polars as pl
from scipy.stats import linregress


OPTICAL_COLS: tuple[str, ...] = (
    "SCA635",
    "SCA525",
    "SCA450",
    "BSC635",
    "BSC525",
    "BSC450",
)
METEO_COLS: tuple[str, ...] = ("P", "T_sample", "T_enclosure", "RH")

QC_VALID_AMBIENT = 0
QC_ZERO_CHECK = 686
QC_SPAN_CHECK = 687
QC_EXPIRED_ZERO = 699
QC_OTHER_NON_AMBIENT = 999

QC_L2_VALID = 0
QC_L2_HIGH_RH = 640
QC_L2_LOW_COVERAGE = 699
QC_L2_OUT_OF_BOUNDS = 999

# Müller et al. (2011), Atmos. Meas. Tech., 4, 1291-1303, Aurora 3000 "no cut":
# Table 3b: Total scattering truncation factor C_ts = a + b * alpha_ts^*
MULLER2011_NO_CUT_TS: dict[int, dict[str, object]] = {
    450: {"pair": (450, 525), "a": 1.455, "b": -0.189},
    525: {"pair": (450, 635), "a": 1.434, "b": -0.176},
    635: {"pair": (525, 635), "a": 1.403, "b": -0.156},
}
# Table 3a: Backscattering truncation factor C_bs ("no cut" constant factors)
MULLER2011_NO_CUT_BS: dict[int, float] = {
    450: 0.963,  # +/- 0.040
    525: 0.971,  # +/- 0.047
    635: 0.968,  # +/- 0.043
}

# Ecotech Aurora 3000 User Manual Rev 1.5, Table 2:
# Theoretical STP (273.15 K, 1013.25 mbar) span gas readings with air Rayleigh subtracted [Mm^-1].
SPAN_GAS_TARGETS_STP: dict[str, dict[str, float]] = {
    "CO2": {
        "SCA635": 11.15,
        "SCA525": 23.86,
        "SCA450": 44.21,
        "BSC635": 5.58,
        "BSC525": 11.93,
        "BSC450": 22.11,
    },
    "FM200": {
        "SCA635": 99.02,
        "SCA525": 211.93,
        "SCA450": 392.68,
        "BSC635": 49.51,
        "BSC525": 105.97,
        "BSC450": 196.34,
    },
}


@dataclass
class NepheConfig:
    """Configuration for Aurora 3000 L0-to-L2 processing and QA/QC checks.

    Attributes
    ----------
    purge_sec : float, optional
        Leading purge duration trimmed from each Zero Check episode (s).
    tail_trim_sec : float, optional
        Trailing tail duration trimmed from each Zero Check episode (s).
    event_gap_sec : float, optional
        Gap threshold separating distinct Zero or Span Check episodes (s).
    min_trimmed_duration_sec : float, optional
        Minimum valid trimmed duration required for Zero Checks (s).
    min_samples : int, optional
        Minimum sample count required in a valid Zero Check.
    max_zero_std : float, optional
        Maximum allowed Zero Check noise standard deviation (Mm^-1).
    max_zero_iqr : float, optional
        Maximum allowed Zero Check interquartile range (Mm^-1).
    max_abs_baseline : float, optional
        Maximum absolute zero offset allowed before failure (Mm^-1).
    max_regime_gap_hours : float, optional
        Telemetry outage duration triggering an independent regime break (h).
    max_extrap_hours : float, optional
        Maximum edge extrapolation span outside bracketing Zero Checks (h).
    interp_method : {'linear', 'step'}, optional
        Within-regime zero-baseline interpolation mode.
    span_purge_sec, span_tail_trim_sec : float, optional
        Leading/trailing trim windows for Span Check episodes (s).
    min_span_trimmed_sec, min_span_samples : float, int, optional
        Minimum trimmed Span Check duration (s) and sample count.
    max_span_rel_std, min_span_cal_stability_pct, max_span_raw_std : float, optional
        Span Check steady-state stability bounds (rel. std, %, and Mm^-1).
    span_tolerance_warn, span_tolerance_fail : float, optional
        Relative Span Check error thresholds triggering ``WARN`` or ``FAIL``.
    span_gas_mode : {'auto', 'CO2', 'FM200'}, optional
        Span calibration gas selection mode.
    span_norm_mode : {'STP', 'auto'}, optional
        Reference gas target basis: STP (273.15 K, 1013.25 hPa) or auto-detect.
    span_adjacent_zero_max_hours : float, optional
        Maximum temporal offset pairing a Span Check to a valid Zero Check (h).
    manual_blacklist : str, pathlib.Path, polars.DataFrame, or None, optional
        Scoped maintenance blacklist intervals (``all_including_cal`` vs
        ``ambient_only``).
    apply_span_gain_correction : bool, optional
        Whether to apply piecewise epoch span gain factors to L1 output.
    write_l1_1min : bool, optional
        Also export 1-minute resampled L1 Parquet alongside 1-hour output.
    span_fit_method : {'epoch_median', 'piecewise_linear'}, optional
        Gain estimation method within each calibration epoch.
    span_gain_fit_max_abs_err : float, optional
        Maximum relative error allowed for eligible span gain points.
    span_step_threshold, span_step_threshold_bsc : float, optional
        Step thresholds on SCA and BSC median shifts triggering epoch splits.
    span_min_side_samples : int, optional
        Minimum valid Span Checks required on each side of a step split.
    span_max_gap_days : float, optional
        Inter-span gap threshold forcing an epoch boundary (days).
    force_span_break_on_cal : bool, optional
        Force calibration epoch boundaries on Span Cal (``major_state=='01'``).
    span_epoch_breaks : tuple of datetime.datetime or None, optional
        Optional manual calibration epoch break timestamps overriding auto-fit.
    truncation_mode : {'no_cut'}, optional
        Muller et al. (2011) truncation parameterization mode.
    backscatter_corr : {'muller2011', 'unity'}, optional
        Backscatter truncation mode (Table 3a factors or unity).
    sae_clamp : tuple of (float, float), optional
        Clamp range ``(min_sae, max_sae)`` for effective truncation SAE
        (default ``(-1.0, 3.0)``).
    min_sca_for_sae : float, optional
        Minimum scattering coefficient (Mm^-1) for valid raw truncation SAE
        (default ``0.1`` Mm^-1).
    sae_fallback_window_hours : int, optional
        Centered rolling fallback window width (h) for missing SAE pairs.
    default_sae : float, optional
        Ultimate fallback SAE when rolling windows lack valid scattering.
    min_hourly_ambient_samples : int, optional
        Minimum valid ambient samples required per hourly L2 average.
    post_l2_min_limit : float or None, optional
        Physical lower limit (Mm^-1) below which L2 values are masked to null
        (default ``-5.0`` Mm^-1; set ``None`` to disable).
    bsc_gt_sca_tolerance : float, optional
        Tolerance (Mm^-1) above ``SCA`` before ``flag_bsc_gt_sca`` masks ``BSC``.
    rh_flag_threshold : float, optional
        Sample relative humidity cutoff (%) raising ``QC_L2_HIGH_RH`` (640).
    rayleigh_leak_sae_threshold : float, optional
        Raw SAE threshold flagging suspect Rayleigh/CO2 leak hours.
    min_sca_for_rayleigh_leak : float, optional
        Minimum scattering coefficient (Mm^-1) required on both pair channels
        before ``rayleigh_leak_sae_threshold`` triggers (default ``1.0`` Mm^-1).
    """

    # Zero Check & L1 parameters
    purge_sec: float = 180.0
    tail_trim_sec: float = 30.0
    event_gap_sec: float = 600.0
    min_trimmed_duration_sec: float = 120.0
    min_samples: int = 20
    max_zero_std: float = 2.0
    max_zero_iqr: float = 2.5
    max_abs_baseline: float = 30.0
    max_regime_gap_hours: float = 48.0
    max_extrap_hours: float = 48.0
    interp_method: str = "linear"

    # Span Check parameters
    span_purge_sec: float = 180.0
    span_tail_trim_sec: float = 30.0
    min_span_trimmed_sec: float = 120.0
    min_span_samples: int = 20
    max_span_rel_std: float = 0.05
    min_span_cal_stability_pct: float = 95.0
    max_span_raw_std: float = 3.5
    span_tolerance_warn: float = 0.01
    span_tolerance_fail: float = 0.05
    span_gas_mode: str = "auto"
    span_norm_mode: str = "STP"
    span_adjacent_zero_max_hours: float = 48.0

    # Upstream scoped calibration blacklist
    manual_blacklist: str | Path | pl.DataFrame | None = None

    # Epoch-based Span Gain Correction parameters
    apply_span_gain_correction: bool = True
    write_l1_1min: bool = False
    span_fit_method: str = "epoch_median"
    span_gain_fit_max_abs_err: float = 0.20
    span_step_threshold: float = 0.04
    span_step_threshold_bsc: float = 0.08
    span_min_side_samples: int = 3
    span_max_gap_days: float = 370.0
    force_span_break_on_cal: bool = True
    span_epoch_breaks: tuple[dt.datetime, ...] | None = None

    # L2 Truncation & Screening parameters (Muller et al. 2011, no_cut Tables 3a & 3b)
    truncation_mode: str = "no_cut"
    backscatter_corr: str = "muller2011"
    sae_clamp: tuple[float, float] = (-1.0, 3.0)
    min_sca_for_sae: float = 0.1
    sae_fallback_window_hours: int = 168
    default_sae: float = 1.3
    min_hourly_ambient_samples: int = 300
    post_l2_min_limit: float | None = -5.0
    bsc_gt_sca_tolerance: float = 0.5
    rh_flag_threshold: float = 40.0
    rayleigh_leak_sae_threshold: float = 3.2
    min_sca_for_rayleigh_leak: float = 1.0

    def __post_init__(self) -> None:
        if self.purge_sec < 0 or self.tail_trim_sec < 0:
            raise ValueError("purge_sec and tail_trim_sec must be non-negative")
        if self.span_purge_sec < 0 or self.span_tail_trim_sec < 0:
            raise ValueError("span_purge_sec and span_tail_trim_sec must be non-negative")
        if self.event_gap_sec <= 0 or self.min_trimmed_duration_sec <= 0 or self.min_span_trimmed_sec <= 0:
            raise ValueError("event_gap_sec and minimum trimmed durations must be positive")
        if self.min_samples < 1 or self.min_span_samples < 1:
            raise ValueError("min_samples and min_span_samples must be at least 1")
        if self.interp_method not in {"linear", "step"}:
            raise ValueError("interp_method must be 'linear' or 'step'")
        if self.span_gas_mode not in {"auto", "CO2", "FM200"}:
            raise ValueError("span_gas_mode must be 'auto', 'CO2', or 'FM200'")
        if self.span_norm_mode not in {"STP", "auto"}:
            raise ValueError("span_norm_mode must be 'STP' or 'auto'")
        if self.span_fit_method not in {"epoch_median", "piecewise_linear"}:
            raise ValueError("span_fit_method must be 'epoch_median' or 'piecewise_linear'")
        if self.truncation_mode not in {"no_cut"}:
            raise ValueError("truncation_mode must be 'no_cut'")
        if self.backscatter_corr not in {"muller2011", "unity"}:
            raise ValueError("backscatter_corr must be 'muller2011' or 'unity'")
        if len(self.sae_clamp) != 2 or self.sae_clamp[0] > self.sae_clamp[1]:
            raise ValueError("sae_clamp must be a (low, high) pair with low <= high")
        if self.sae_fallback_window_hours < 1 or self.min_hourly_ambient_samples < 1:
            raise ValueError("sae_fallback_window_hours and min_hourly_ambient_samples must be at least 1")
        if self.bsc_gt_sca_tolerance < 0 or self.min_sca_for_rayleigh_leak < 0:
            raise ValueError("bsc_gt_sca_tolerance and min_sca_for_rayleigh_leak must be non-negative")
        if self.span_step_threshold <= 0 or self.span_step_threshold_bsc <= 0:
            raise ValueError("span_step_threshold and span_step_threshold_bsc must be positive")
        if self.span_min_side_samples < 1 or self.span_max_gap_days <= 0:
            raise ValueError("span_min_side_samples must be at least 1 and span_max_gap_days must be positive")


def _load_cal_blacklist_intervals(
    manual_blacklist: str | Path | pl.DataFrame | None,
) -> pl.DataFrame:
    """Load blacklist intervals where scope=='all_including_cal' (or all rows if no scope col)."""
    empty = pl.DataFrame(schema={"start_time": pl.Datetime("us"), "end_time": pl.Datetime("us")})
    if manual_blacklist is None:
        return empty

    if isinstance(manual_blacklist, pl.DataFrame):
        df = manual_blacklist
    else:
        path = Path(manual_blacklist)
        if not path.is_file():
            raise FileNotFoundError(f"Manual blacklist file not found: {path}")
        df = pl.read_csv(path)

    if df.is_empty():
        return empty
    if "start_time" not in df.columns or "end_time" not in df.columns:
        raise ValueError("manual_blacklist must contain 'start_time' and 'end_time' columns")

    if "scope" in df.columns:
        df = df.filter(pl.col("scope").cast(pl.String).str.strip_chars() == "all_including_cal")
    if df.is_empty():
        return empty

    def _to_dt(col_name: str) -> pl.Expr:
        dt_type = df.schema[col_name]
        if dt_type in (pl.String, pl.Utf8):
            return (
                pl.col(col_name)
                .str.strip_chars()
                .str.to_datetime(strict=False, time_unit="us")
                .alias(col_name)
            )
        return pl.col(col_name).cast(pl.Datetime("us")).alias(col_name)

    return (
        df.select([_to_dt("start_time"), _to_dt("end_time")])
        .filter(pl.col("start_time").is_not_null() & pl.col("end_time").is_not_null())
    )


def _cal_blacklist_overlap_expr(manual_blacklist: str | Path | pl.DataFrame | None) -> pl.Expr:
    """Return boolean expression True where [t_raw_start, t_raw_end] overlaps an all_including_cal window."""
    cal_bl = _load_cal_blacklist_intervals(manual_blacklist)
    if cal_bl.is_empty():
        return pl.lit(False)
    return pl.any_horizontal(
        [
            (pl.lit(r["end_time"]) >= pl.col("t_raw_start"))
            & (pl.lit(r["start_time"]) <= pl.col("t_raw_end"))
            for r in cal_bl.iter_rows(named=True)
        ]
    )


# Backward-compatible alias for earlier Zero Check tests/scripts
AuroraZeroConfig = NepheConfig


@dataclass
class NepheWorkflowResult:
    """Container returned by :func:`process_aurora_l0_to_l1` and :func:`run_aurora_workflow`.

    Attributes
    ----------
    zeros_df : polars.DataFrame
        Catalog of extracted Zero Check episodes and QC flags.
    spans_df : polars.DataFrame
        Catalog of Span Check episodes, detected gas, STP targets, and gains.
    regime_breaks : list of datetime.datetime
        Detected calibration/telemetry continuity break timestamps.
    span_epochs_df : polars.DataFrame or None, optional
        Channel-wise piecewise span gain epoch fits.
    l1_1min : polars.DataFrame or None, optional
        1-minute resampled zero- and span-corrected L1 DataFrame (Mm^-1).
    l1_1h : polars.DataFrame or None, optional
        1-hour resampled zero- and span-corrected L1 DataFrame (Mm^-1).
    l2_1h : polars.DataFrame or None, optional
        Hourly truncation-corrected L2 DataFrame (``SCA*_L2``, ``BSC*_L2`` in
        Mm^-1, ``SAE_L2_*``, ``BSF_*``, ``g_*``, ``l2_qc_flag``).
    audit : dict, optional
        Summary counts and QC breakdowns across processing stages.
    """

    zeros_df: pl.DataFrame
    spans_df: pl.DataFrame
    regime_breaks: list[dt.datetime]
    span_epochs_df: pl.DataFrame | None = None
    l1_1min: pl.DataFrame | None = None
    l1_1h: pl.DataFrame | None = None
    l2_1h: pl.DataFrame | None = None
    audit: dict = field(default_factory=dict)


def _state_exprs() -> list[pl.Expr]:
    dio = pl.col("DIO_state")
    maj = pl.col("major_state")
    return [
        ((dio == "AB") | maj.is_in(["02", "04", "05"])).alias("is_zero"),
        ((dio == "93") | maj.is_in(["01", "03"])).alias("is_span"),
        maj.is_in(["01", "02", "05"]).alias("is_cal_break"),
        ((maj == "00") & (dio == "07")).alias("is_ambient"),
    ]


def _classify_aurora_states(data: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Classify Aurora 3000 hardware operating states from major_state and DIO_state."""
    return data.with_columns(_state_exprs())


def _base_event_schema(id_col: str) -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        id_col: pl.UInt32,
        "t_raw_start": pl.Datetime("us"),
        "t_raw_end": pl.Datetime("us"),
        "raw_duration_sec": pl.Float64,
        "n_raw_rows": pl.UInt32,
        "trigger_type": pl.String,
        "major_states_present": pl.String,
        "t_trim_start": pl.Datetime("us"),
        "t_trim_end": pl.Datetime("us"),
        "trimmed_duration_sec": pl.Float64,
        "n_trimmed_rows": pl.UInt32,
        "t_mid": pl.Datetime("us"),
    }
    for col in OPTICAL_COLS:
        schema[f"{col}_median"] = pl.Float64
        schema[f"{col}_mean"] = pl.Float64
        schema[f"{col}_std"] = pl.Float64
        schema[f"{col}_iqr"] = pl.Float64
        schema[f"{col}_n"] = pl.UInt32
    for col in METEO_COLS:
        schema[f"{col}_median"] = pl.Float64
    return schema


def _aggregate_trimmed_events(
    df_filtered: pl.DataFrame,
    *,
    id_col: str,
    internal_states: tuple[str, ...],
    external_trigger_label: str,
    purge_sec: float,
    tail_trim_sec: float,
    event_gap_sec: float,
) -> pl.DataFrame:
    """Segment sorted calibration rows into timestamp-trimmed episodes with summary stats."""
    base_schema = _base_event_schema(id_col)
    if df_filtered.is_empty():
        return pl.DataFrame(schema=base_schema)

    gap_expr = (
        pl.col("date_time").diff().dt.total_microseconds().fill_null(0) / 1_000_000.0
    ) > event_gap_sec
    df_ev = df_filtered.with_columns((gap_expr.cast(pl.UInt32).cum_sum() + 1).alias(id_col))

    raw_events = (
        df_ev.group_by(id_col)
        .agg(
            [
                pl.col("date_time").min().alias("t_raw_start"),
                pl.col("date_time").max().alias("t_raw_end"),
                pl.len().cast(pl.UInt32).alias("n_raw_rows"),
                pl.col("major_state").is_in(list(internal_states)).any().alias("_has_internal"),
                pl.col("major_state").unique().sort().str.join(",").alias("major_states_present"),
            ]
        )
        .with_columns(
            [
                (
                    (pl.col("t_raw_end") - pl.col("t_raw_start")).dt.total_microseconds()
                    / 1_000_000.0
                ).alias("raw_duration_sec"),
                pl.when(pl.col("_has_internal"))
                .then(pl.lit("internal_major_state"))
                .otherwise(pl.lit(external_trigger_label))
                .alias("trigger_type"),
            ]
        )
        .drop("_has_internal")
        .sort(id_col)
    )

    purge_us = int(round(purge_sec * 1_000_000))
    tail_us = int(round(tail_trim_sec * 1_000_000))

    df_trimmed = (
        df_ev.with_columns(
            [
                (pl.col("date_time").min().over(id_col) + pl.duration(microseconds=purge_us)).alias(
                    "_t_trim_lo"
                ),
                (pl.col("date_time").max().over(id_col) - pl.duration(microseconds=tail_us)).alias(
                    "_t_trim_hi"
                ),
            ]
        )
        .filter((pl.col("date_time") >= pl.col("_t_trim_lo")) & (pl.col("date_time") <= pl.col("_t_trim_hi")))
    )

    if df_trimmed.is_empty():
        empty_trim = pl.DataFrame(schema=base_schema).select(
            [id_col] + [c for c in base_schema if c not in raw_events.columns]
        )
        merged = raw_events.join(empty_trim, on=id_col, how="left")
    else:
        opt_aggs: list[pl.Expr] = []
        for col in OPTICAL_COLS:
            opt_aggs.extend(
                [
                    pl.col(col).median().cast(pl.Float64).alias(f"{col}_median"),
                    pl.col(col).mean().cast(pl.Float64).alias(f"{col}_mean"),
                    pl.col(col).std().cast(pl.Float64).alias(f"{col}_std"),
                    (pl.col(col).quantile(0.75) - pl.col(col).quantile(0.25))
                    .cast(pl.Float64)
                    .alias(f"{col}_iqr"),
                    pl.col(col).drop_nulls().len().cast(pl.UInt32).alias(f"{col}_n"),
                ]
            )
        met_aggs = [
            pl.col(col).median().cast(pl.Float64).alias(f"{col}_median")
            for col in METEO_COLS
            if col in df_trimmed.columns
        ]
        trim_stats = (
            df_trimmed.group_by(id_col)
            .agg(
                [
                    pl.col("date_time").min().alias("t_trim_start"),
                    pl.col("date_time").max().alias("t_trim_end"),
                    pl.len().cast(pl.UInt32).alias("n_trimmed_rows"),
                    *opt_aggs,
                    *met_aggs,
                ]
            )
            .with_columns(
                [
                    (
                        (pl.col("t_trim_end") - pl.col("t_trim_start")).dt.total_microseconds()
                        / 1_000_000.0
                    ).alias("trimmed_duration_sec"),
                    (
                        pl.col("t_trim_start")
                        + (pl.col("t_trim_end") - pl.col("t_trim_start")) / 2
                    ).alias("t_mid"),
                ]
            )
        )
        merged = raw_events.join(trim_stats, on=id_col, how="left")

    return merged.with_columns(
        [
            pl.col("n_trimmed_rows").fill_null(0),
            *[pl.col(f"{col}_n").fill_null(0) for col in OPTICAL_COLS],
        ]
    )


def _extract_zero_events(
    lf: pl.LazyFrame | pl.DataFrame,
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Extract, time-trim, and quality-screen Aurora 3000 Zero Check episodes."""
    cfg = config or NepheConfig()
    lazy = lf.lazy() if isinstance(lf, pl.DataFrame) else lf

    needed = ["date_time", "major_state", "DIO_state", *OPTICAL_COLS, *METEO_COLS]
    avail_cols = [c for c in needed if c in lazy.collect_schema().names()]
    z_df = (
        _classify_aurora_states(lazy.select(avail_cols))
        .filter(pl.col("is_zero") & pl.col("date_time").is_not_null())
        .sort("date_time")
        .collect()
    )

    merged = _aggregate_trimmed_events(
        z_df,
        id_col="event_id",
        internal_states=("02", "04", "05"),
        external_trigger_label="external_DIO_AB",
        purge_sec=cfg.purge_sec,
        tail_trim_sec=cfg.tail_trim_sec,
        event_gap_sec=cfg.event_gap_sec,
    )

    out_cols = list(_base_event_schema("event_id").keys()) + ["is_valid_zero", "zero_qc_reason"]
    if merged.is_empty():
        return merged.with_columns(
            [
                pl.Series("is_valid_zero", [], dtype=pl.Boolean),
                pl.Series("zero_qc_reason", [], dtype=pl.String),
            ]
        ).select(out_cols)

    dur_fail = pl.col("trimmed_duration_sec").is_null() | (
        pl.col("trimmed_duration_sec") < cfg.min_trimmed_duration_sec
    )
    any_present = pl.any_horizontal([pl.col(f"{col}_n") > 0 for col in OPTICAL_COLS])

    low_n_fail = pl.any_horizontal(
        [(pl.col(f"{col}_n") > 0) & (pl.col(f"{col}_n") < cfg.min_samples) for col in OPTICAL_COLS]
    )
    high_std_fail = pl.any_horizontal(
        [
            (pl.col(f"{col}_n") > 0)
            & (pl.col(f"{col}_std").is_null() | (pl.col(f"{col}_std") > cfg.max_zero_std))
            for col in OPTICAL_COLS
        ]
    )
    high_iqr_fail = pl.any_horizontal(
        [
            (pl.col(f"{col}_n") > 0)
            & (pl.col(f"{col}_iqr").is_null() | (pl.col(f"{col}_iqr") > cfg.max_zero_iqr))
            for col in OPTICAL_COLS
        ]
    )
    abs_base_fail = pl.any_horizontal(
        [
            (pl.col(f"{col}_n") > 0)
            & (
                pl.col(f"{col}_median").is_null()
                | (pl.col(f"{col}_median").abs() > cfg.max_abs_baseline)
            )
            for col in OPTICAL_COLS
        ]
    )

    bl_cal_fail = _cal_blacklist_overlap_expr(cfg.manual_blacklist)

    reason_parts = pl.concat_list(
        [
            pl.when(dur_fail).then(pl.lit("short_trimmed_duration")).otherwise(None),
            pl.when(~any_present & ~dur_fail).then(pl.lit("all_optical_null")).otherwise(None),
            pl.when(~dur_fail & low_n_fail).then(pl.lit("low_sample_count")).otherwise(None),
            pl.when(~dur_fail & high_std_fail).then(pl.lit("high_std")).otherwise(None),
            pl.when(~dur_fail & high_iqr_fail).then(pl.lit("high_iqr")).otherwise(None),
            pl.when(~dur_fail & abs_base_fail).then(pl.lit("baseline_out_of_bounds")).otherwise(None),
            pl.when(bl_cal_fail).then(pl.lit("manual_blacklist_cal")).otherwise(None),
        ]
    ).list.drop_nulls()

    is_valid = (
        (~dur_fail)
        & any_present
        & (~low_n_fail)
        & (~high_std_fail)
        & (~high_iqr_fail)
        & (~abs_base_fail)
        & (~bl_cal_fail)
    )

    return (
        merged.with_columns(
            [
                is_valid.alias("is_valid_zero"),
                pl.when(is_valid)
                .then(pl.lit("ok"))
                .otherwise(reason_parts.list.join(";"))
                .alias("zero_qc_reason"),
            ]
        )
        .select(out_cols)
        .sort("t_raw_start")
    )


def _empty_span_events_df() -> pl.DataFrame:
    schema = _base_event_schema("span_event_id")
    schema["paired_zero_event_id"] = pl.UInt32
    schema["zero_offset_hours"] = pl.Float64
    schema["has_valid_zero_ref"] = pl.Boolean
    for col in OPTICAL_COLS:
        schema[f"{col}_zero_baseline"] = pl.Float64
        schema[f"{col}_span_corr"] = pl.Float64
    schema["detected_gas"] = pl.String
    schema["detected_norm_mode"] = pl.String
    for col in OPTICAL_COLS:
        schema[f"ref_{col}"] = pl.Float64
        schema[f"{col}_rel_err"] = pl.Float64
        schema[f"{col}_gain_factor"] = pl.Float64
        schema[f"{col}_rel_std"] = pl.Float64
        schema[f"{col}_cal_stability_pct"] = pl.Float64
        schema[f"{col}_gain_eligible"] = pl.Boolean
    schema["is_valid_span"] = pl.Boolean
    schema["is_usable_for_gain_fit"] = pl.Boolean
    schema["span_qc_status"] = pl.String
    return pl.DataFrame(schema=schema)


def _extract_span_events(
    lf: pl.LazyFrame | pl.DataFrame,
    zeros_df: pl.DataFrame,
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Extract, zero-correct, gas-identify, and evaluate Aurora 3000 Span Check episodes."""
    cfg = config or NepheConfig()
    lazy = lf.lazy() if isinstance(lf, pl.DataFrame) else lf

    needed = ["date_time", "major_state", "DIO_state", *OPTICAL_COLS, *METEO_COLS]
    avail_cols = [c for c in needed if c in lazy.collect_schema().names()]
    sp_df = (
        _classify_aurora_states(lazy.select(avail_cols))
        .filter(pl.col("is_span") & pl.col("date_time").is_not_null())
        .sort("date_time")
        .collect()
    )
    if sp_df.is_empty():
        return _empty_span_events_df()

    events = _aggregate_trimmed_events(
        sp_df,
        id_col="span_event_id",
        internal_states=("01", "03"),
        external_trigger_label="external_DIO_93",
        purge_sec=cfg.span_purge_sec,
        tail_trim_sec=cfg.span_tail_trim_sec,
        event_gap_sec=cfg.event_gap_sec,
    ).with_columns(pl.coalesce([pl.col("t_mid"), pl.col("t_raw_start")]).alias("_t_join"))

    # Pair each span episode with nearest valid Zero Check within +/- span_adjacent_zero_max_hours
    # (ignoring regime breaks so full-cal 01 Span Cal pairs directly with the adjacent 02 Zero Cal).
    valid_zeros = zeros_df.filter(pl.col("is_valid_zero") & pl.col("t_mid").is_not_null()).sort("t_mid")
    if valid_zeros.is_empty():
        events = events.with_columns(
            [
                pl.lit(None, dtype=pl.UInt32).alias("paired_zero_event_id"),
                pl.lit(None, dtype=pl.Float64).alias("zero_offset_hours"),
                pl.lit(False).alias("has_valid_zero_ref"),
                *[pl.lit(None, dtype=pl.Float64).alias(f"{c}_zero_baseline") for c in OPTICAL_COLS],
                *[pl.lit(None, dtype=pl.Float64).alias(f"{c}_span_corr") for c in OPTICAL_COLS],
            ]
        )
    else:
        z_lookup = valid_zeros.select(
            [
                pl.col("event_id").cast(pl.UInt32).alias("paired_zero_event_id"),
                pl.col("t_mid").alias("_z_t_mid"),
                *[pl.col(f"{c}_median").alias(f"{c}_zero_baseline") for c in OPTICAL_COLS],
            ]
        ).sort("_z_t_mid")
        events = (
            events.sort("_t_join")
            .join_asof(
                z_lookup,
                left_on="_t_join",
                right_on="_z_t_mid",
                strategy="nearest",
                tolerance=dt.timedelta(hours=cfg.span_adjacent_zero_max_hours),
            )
            .with_columns(
                [
                    (pl.col("paired_zero_event_id").is_not_null() & pl.col("t_mid").is_not_null()).alias(
                        "has_valid_zero_ref"
                    ),
                    pl.when(pl.col("paired_zero_event_id").is_not_null() & pl.col("t_mid").is_not_null())
                    .then(
                        (pl.col("t_mid") - pl.col("_z_t_mid")).dt.total_microseconds().abs()
                        / 3_600_000_000.0
                    )
                    .otherwise(None)
                    .cast(pl.Float64)
                    .alias("zero_offset_hours"),
                ]
            )
            .with_columns(
                [
                    pl.when(pl.col("has_valid_zero_ref"))
                    .then(pl.col(f"{c}_median") - pl.col(f"{c}_zero_baseline"))
                    .otherwise(None)
                    .cast(pl.Float64)
                    .alias(f"{c}_span_corr")
                    for c in OPTICAL_COLS
                ]
            )
            .drop("_z_t_mid")
        )

    events = events.drop("_t_join")

    short_fail = pl.col("trimmed_duration_sec").is_null() | (
        pl.col("trimmed_duration_sec") < cfg.min_span_trimmed_sec
    ) | (pl.col("SCA525_n") < cfg.min_span_samples)
    no_zero_fail = ~pl.col("has_valid_zero_ref")

    # Separate missing preconditions cleanly from empty cylinders
    sca525_corr = pl.col("SCA525_span_corr")
    if cfg.span_gas_mode == "auto":
        gas_expr = (
            pl.when(short_fail | no_zero_fail | sca525_corr.is_null())
            .then(pl.lit("UNKNOWN_NO_ZERO_OR_SHORT"))
            .when(sca525_corr < 5.0)
            .then(pl.lit("EMPTY_OR_NO_GAS"))
            .when(sca525_corr < 65.0)
            .then(pl.lit("CO2"))
            .otherwise(pl.lit("FM200"))
        )
    else:
        gas_expr = (
            pl.when(short_fail | no_zero_fail | sca525_corr.is_null())
            .then(pl.lit("UNKNOWN_NO_ZERO_OR_SHORT"))
            .when(sca525_corr < 5.0)
            .then(pl.lit("EMPTY_OR_NO_GAS"))
            .otherwise(pl.lit(cfg.span_gas_mode))
        )
    events = events.with_columns(gas_expr.alias("detected_gas"))

    # Scale STP targets (273.15 K, 1013.25 hPa) by P/1013.25 if unnormalized.
    p_ratio = (
        pl.when(pl.col("P_median").is_not_null() & (pl.col("P_median") > 0))
        .then(pl.col("P_median") / 1013.25)
        .otherwise(1.0)
    )
    stp_525_expr = (
        pl.when(pl.col("detected_gas") == "CO2")
        .then(pl.lit(SPAN_GAS_TARGETS_STP["CO2"]["SCA525"]))
        .when(pl.col("detected_gas") == "FM200")
        .then(pl.lit(SPAN_GAS_TARGETS_STP["FM200"]["SCA525"]))
        .otherwise(None)
    )
    amb_525_expr = stp_525_expr * p_ratio

    is_known_gas = pl.col("detected_gas").is_in(["CO2", "FM200"])
    if cfg.span_norm_mode == "STP":
        norm_mode_expr = (
            pl.when(~is_known_gas)
            .then(pl.lit("N/A"))
            .otherwise(pl.lit("STP_273K_1013hPa"))
        )
    else:
        norm_mode_expr = (
            pl.when(~is_known_gas)
            .then(pl.lit("N/A"))
            .when((sca525_corr - stp_525_expr).abs() <= (sca525_corr - amb_525_expr).abs())
            .then(pl.lit("STP_273K_1013hPa"))
            .otherwise(pl.lit("AMBIENT_P_UNNORMALIZED"))
        )
    events = events.with_columns(norm_mode_expr.alias("detected_norm_mode"))

    scale_expr = (
        pl.when(pl.col("detected_norm_mode") == "STP_273K_1013hPa")
        .then(1.0)
        .when(pl.col("detected_norm_mode") == "AMBIENT_P_UNNORMALIZED")
        .then(p_ratio)
        .otherwise(None)
    )

    ref_exprs: list[pl.Expr] = []
    for col in OPTICAL_COLS:
        co2_val = SPAN_GAS_TARGETS_STP["CO2"][col]
        fm_val = SPAN_GAS_TARGETS_STP["FM200"][col]
        base_target = (
            pl.when(pl.col("detected_gas") == "CO2")
            .then(pl.lit(co2_val))
            .when(pl.col("detected_gas") == "FM200")
            .then(pl.lit(fm_val))
            .otherwise(None)
        )
        ref_exprs.append((base_target * scale_expr).cast(pl.Float64).alias(f"ref_{col}"))
    events = events.with_columns(ref_exprs)

    metric_exprs: list[pl.Expr] = []
    for col in OPTICAL_COLS:
        corr = pl.col(f"{col}_span_corr")
        ref = pl.col(f"ref_{col}")
        std_c = pl.col(f"{col}_std")
        n_c = pl.col(f"{col}_n")
        metric_exprs.extend(
            [
                pl.when(corr.is_not_null() & ref.is_not_null() & (ref > 0))
                .then((corr - ref) / ref)
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"{col}_rel_err"),
                pl.when(corr.is_not_null() & ref.is_not_null() & (corr != 0))
                .then(ref / corr)
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"{col}_gain_factor"),
                pl.when(corr.is_not_null() & std_c.is_not_null() & (corr.abs() > 0))
                .then(std_c / corr.abs())
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"{col}_rel_std"),
                pl.when(
                    corr.is_not_null()
                    & std_c.is_not_null()
                    & (n_c > 0)
                    & (corr.abs() > 0)
                )
                # Steady-state stability metric: 100 * (1 - 2 * SE / |mean|).
                .then(100.0 * (1.0 - (2.0 * (std_c / n_c.cast(pl.Float64).sqrt())) / corr.abs()))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"{col}_cal_stability_pct"),
            ]
        )
    events = events.with_columns(metric_exprs)

    empty_fail = pl.col("detected_gas") == "EMPTY_OR_NO_GAS"
    noise_fail = (
        pl.col("SCA525_cal_stability_pct").is_null()
        | (pl.col("SCA525_cal_stability_pct") < cfg.min_span_cal_stability_pct)
        | pl.col("SCA525_std").is_null()
        | (pl.col("SCA525_std") > cfg.max_span_raw_std)
    )
    err_abs = pl.col("SCA525_rel_err").abs()
    bl_cal_fail = _cal_blacklist_overlap_expr(cfg.manual_blacklist)

    qc_status_expr = (
        pl.when(bl_cal_fail)
        .then(pl.lit("manual_blacklist_cal"))
        .when(short_fail)
        .then(pl.lit("short_or_low_n"))
        .when(no_zero_fail)
        .then(pl.lit("missing_zero_ref"))
        .when(empty_fail)
        .then(pl.lit("empty_no_gas"))
        .when(noise_fail)
        .then(pl.lit("unstable_noise"))
        .when(err_abs <= cfg.span_tolerance_warn)
        .then(pl.lit("pass"))
        .when(err_abs <= cfg.span_tolerance_fail)
        .then(pl.lit("warn_recal"))
        .otherwise(pl.lit("fail_out_of_tol"))
        .alias("span_qc_status")
    )

    ch_elig_exprs = [
        (
            (~bl_cal_fail)
            & is_known_gas
            & (~short_fail)
            & pl.col("has_valid_zero_ref")
            & (pl.col(f"{col}_n") >= cfg.min_span_samples)
            & pl.col(f"{col}_cal_stability_pct").is_not_null()
            & (pl.col(f"{col}_cal_stability_pct") >= cfg.min_span_cal_stability_pct)
            & pl.col(f"{col}_std").is_not_null()
            & (pl.col(f"{col}_std") <= cfg.max_span_raw_std)
            & pl.col(f"{col}_rel_err").is_not_null()
            & (pl.col(f"{col}_rel_err").abs() <= cfg.span_gain_fit_max_abs_err)
        ).alias(f"{col}_gain_eligible")
        for col in OPTICAL_COLS
    ]

    events = (
        events.with_columns([qc_status_expr, *ch_elig_exprs])
        .with_columns(
            [
                pl.col("span_qc_status").is_in(["pass", "warn_recal"]).alias("is_valid_span"),
                pl.col("SCA525_gain_eligible").alias("is_usable_for_gain_fit"),
            ]
        )
    )

    out_cols = list(_empty_span_events_df().columns)
    return events.select(out_cols).sort("t_raw_start")


def _detect_regime_boundaries(
    lf: pl.LazyFrame | pl.DataFrame,
    config: NepheConfig | None = None,
) -> list[dt.datetime]:
    """Detect baseline continuity break timestamps across shutdown gaps and CalAdjust episodes."""
    cfg = config or NepheConfig()
    lazy = lf.lazy() if isinstance(lf, pl.DataFrame) else lf
    gap_us = int(round(cfg.max_regime_gap_hours * 3_600_000_000))

    gap_df = (
        lazy.select("date_time")
        .filter(pl.col("date_time").is_not_null())
        .sort("date_time")
        .select(
            [
                pl.col("date_time").shift(1).alias("prev_dt"),
                (pl.col("date_time") - pl.col("date_time").shift(1)).dt.total_microseconds().alias("dt_us"),
            ]
        )
        .filter(pl.col("dt_us") > gap_us)
        .collect()
    )
    breaks: set[dt.datetime] = set(gap_df["prev_dt"].drop_nulls().to_list())

    cal_df = (
        lazy.select(["date_time", "major_state"])
        .filter(pl.col("date_time").is_not_null() & pl.col("major_state").is_in(["01", "02", "05"]))
        .sort("date_time")
        .collect()
    )
    if not cal_df.is_empty():
        cal_gap = (
            cal_df["date_time"].diff().dt.total_microseconds().fill_null(0) / 1_000_000.0
        ) > cfg.event_gap_sec
        cal_eps = (
            cal_df.with_columns(cal_gap.cast(pl.UInt32).cum_sum().alias("_ep"))
            .group_by("_ep")
            .agg(pl.col("date_time").max().alias("t_end"))
        )
        breaks.update(cal_eps["t_end"].to_list())

    return sorted(breaks)


def _to_epoch_us(series: pl.Series) -> np.ndarray:
    """Convert a Datetime(us) Polars Series to int64 microseconds since Unix epoch."""
    return series.cast(pl.Datetime("us")).dt.epoch("us").to_numpy().astype(np.int64, copy=False)


def _compute_interpolated_baselines(
    target_times: pl.Series,
    zeros_df: pl.DataFrame,
    regime_breaks: list[dt.datetime],
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Interpolate valid zero baselines onto target timestamps within isolated regimes."""
    cfg = config or NepheConfig()
    n_target = target_times.len()
    if n_target == 0:
        schema: dict[str, pl.DataType] = {
            "date_time": pl.Datetime("us"),
            "regime_id": pl.Int32,
            "nearest_zero_hours": pl.Float64,
            "zero_ref_valid": pl.Boolean,
        }
        for col in OPTICAL_COLS:
            schema[f"{col}_baseline"] = pl.Float64
        return pl.DataFrame(schema=schema)

    t_us = _to_epoch_us(target_times)
    if regime_breaks:
        brk_us = np.sort(_to_epoch_us(pl.Series("b", regime_breaks, dtype=pl.Datetime("us"))))
        target_regimes = np.searchsorted(brk_us, t_us, side="right").astype(np.int32)
    else:
        brk_us = np.empty(0, dtype=np.int64)
        target_regimes = np.zeros(n_target, dtype=np.int32)

    nearest_hours = np.full(n_target, np.nan, dtype=np.float64)
    baselines: dict[str, np.ndarray] = {
        col: np.full(n_target, np.nan, dtype=np.float64) for col in OPTICAL_COLS
    }
    valid_ref = np.zeros(n_target, dtype=bool)

    valid_zeros = zeros_df.filter(pl.col("is_valid_zero") & pl.col("t_mid").is_not_null()).sort("t_mid")
    if not valid_zeros.is_empty():
        z_us = _to_epoch_us(valid_zeros["t_mid"])
        z_regimes = (
            np.searchsorted(brk_us, z_us, side="right").astype(np.int32)
            if brk_us.size > 0
            else np.zeros(len(z_us), dtype=np.int32)
        )
        max_extrap_us = cfg.max_extrap_hours * 3_600_000_000.0

        for reg_id in np.unique(target_regimes):
            z_mask = z_regimes == reg_id
            if not np.any(z_mask):
                continue

            t_mask = target_regimes == reg_id
            reg_t_us = t_us[t_mask]
            reg_z_us = z_us[z_mask]

            pos = np.searchsorted(reg_z_us, reg_t_us, side="left")
            pos_right = np.minimum(pos, len(reg_z_us) - 1)
            pos_left = np.maximum(pos - 1, 0)
            dist_left = np.abs(reg_t_us - reg_z_us[pos_left])
            dist_right = np.abs(reg_z_us[pos_right] - reg_t_us)
            min_dist_us = np.minimum(dist_left, dist_right)

            nearest_hours[t_mask] = min_dist_us / 3_600_000_000.0
            in_window = min_dist_us <= max_extrap_us
            valid_ref[t_mask] = in_window

            if not np.any(in_window):
                continue

            for col in OPTICAL_COLS:
                z_vals = valid_zeros[f"{col}_median"].to_numpy().astype(np.float64, copy=False)[z_mask]
                finite_mask = np.isfinite(z_vals)
                if not np.any(finite_mask):
                    continue

                ch_z_us = reg_z_us[finite_mask]
                ch_z_vals = z_vals[finite_mask]

                c_pos = np.searchsorted(ch_z_us, reg_t_us, side="left")
                c_r = np.minimum(c_pos, len(ch_z_us) - 1)
                c_l = np.maximum(c_pos - 1, 0)
                c_d_l = np.abs(reg_t_us - ch_z_us[c_l])
                c_d_r = np.abs(ch_z_us[c_r] - reg_t_us)
                use_left = c_d_l <= c_d_r
                ch_dist_ok = (np.where(use_left, c_d_l, c_d_r) <= max_extrap_us) & in_window

                if cfg.interp_method == "linear":
                    interp_vals = np.interp(reg_t_us.astype(np.float64), ch_z_us.astype(np.float64), ch_z_vals)
                else:
                    nearest_idx = np.where(use_left, c_l, c_r)
                    interp_vals = ch_z_vals[nearest_idx]

                out_arr = baselines[col][t_mask]
                out_arr[ch_dist_ok] = interp_vals[ch_dist_ok]
                baselines[col][t_mask] = out_arr

    cols_dict: dict[str, pl.Series] = {
        "date_time": target_times.cast(pl.Datetime("us")).alias("date_time"),
        "regime_id": pl.Series("regime_id", target_regimes, dtype=pl.Int32),
        "nearest_zero_hours": pl.Series(
            "nearest_zero_hours",
            np.where(np.isfinite(nearest_hours), nearest_hours, np.nan),
            dtype=pl.Float64,
        ).fill_nan(None),
        "zero_ref_valid": pl.Series("zero_ref_valid", valid_ref, dtype=pl.Boolean),
    }
    for col in OPTICAL_COLS:
        cols_dict[f"{col}_baseline"] = pl.Series(
            f"{col}_baseline", baselines[col], dtype=pl.Float64
        ).fill_nan(None)

    return pl.DataFrame(cols_dict)


def _apply_zero_correction_batch(
    df_l0: pl.DataFrame,
    zeros_df: pl.DataFrame,
    regime_breaks: list[dt.datetime],
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Apply regime-aware zero-baseline subtraction and L1 QC flagging to an L0 batch."""
    cfg = config or NepheConfig()
    if df_l0.is_empty():
        return df_l0.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("nearest_zero_hours"),
                pl.lit(None, dtype=pl.Int16).alias("l1_qc_flag"),
            ]
        )

    classified = _classify_aurora_states(df_l0)
    base_df = _compute_interpolated_baselines(df_l0["date_time"], zeros_df, regime_breaks, cfg)

    work = classified.with_columns(
        [
            base_df["nearest_zero_hours"],
            base_df["zero_ref_valid"],
            *[base_df[f"{col}_baseline"] for col in OPTICAL_COLS],
        ]
    )

    qc_flag_expr = (
        pl.when(pl.col("is_zero"))
        .then(pl.lit(QC_ZERO_CHECK, dtype=pl.Int16))
        .when(pl.col("is_span"))
        .then(pl.lit(QC_SPAN_CHECK, dtype=pl.Int16))
        .when(pl.col("is_ambient") & pl.col("zero_ref_valid"))
        .then(pl.lit(QC_VALID_AMBIENT, dtype=pl.Int16))
        .when(pl.col("is_ambient") & (~pl.col("zero_ref_valid")))
        .then(pl.lit(QC_EXPIRED_ZERO, dtype=pl.Int16))
        .otherwise(pl.lit(QC_OTHER_NON_AMBIENT, dtype=pl.Int16))
        .alias("l1_qc_flag")
    )

    corr_exprs = [
        pl.when(pl.col("is_ambient") & pl.col("zero_ref_valid"))
        .then(pl.col(col) - pl.col(f"{col}_baseline"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias(col)
        for col in OPTICAL_COLS
    ]

    drop_cols = ["is_zero", "is_span", "is_cal_break", "is_ambient", "zero_ref_valid"] + [
        f"{col}_baseline" for col in OPTICAL_COLS
    ]

    return (
        work.with_columns([*corr_exprs, qc_flag_expr])
        .drop(drop_cols)
        .with_columns([pl.col(c).fill_nan(None) for c in OPTICAL_COLS])
    )


def _resample_l1_batch(df_l1: pl.DataFrame, interval: str = "1h") -> pl.DataFrame:
    """Aggregate L1 zero-corrected data into fixed ``1m`` or ``1h`` windows."""
    if df_l1.is_empty():
        return pl.DataFrame()
    if interval not in {"1m", "1h"}:
        raise ValueError("interval must be '1m' or '1h'")

    is_ok = pl.col("l1_qc_flag") == QC_VALID_AMBIENT
    aggs: list[pl.Expr] = [
        pl.len().cast(pl.UInt32).alias("n_total_rows"),
        is_ok.sum().cast(pl.UInt32).alias("n_valid_ambient"),
        (pl.col("l1_qc_flag") == QC_ZERO_CHECK).sum().cast(pl.UInt32).alias("n_zero_rows"),
        (pl.col("l1_qc_flag") == QC_SPAN_CHECK).sum().cast(pl.UInt32).alias("n_span_rows"),
        (pl.col("l1_qc_flag") == QC_EXPIRED_ZERO).sum().cast(pl.UInt32).alias("n_expired_zero_rows"),
        pl.when(is_ok).then(pl.col("nearest_zero_hours")).otherwise(None).mean().alias("nearest_zero_hours_mean"),
    ]
    for col in OPTICAL_COLS:
        valid_val = pl.when(is_ok).then(pl.col(col)).otherwise(None)
        aggs.extend(
            [
                valid_val.mean().cast(pl.Float64).alias(f"{col}_mean"),
                valid_val.std().cast(pl.Float64).alias(f"{col}_std"),
                valid_val.drop_nulls().len().cast(pl.UInt32).alias(f"{col}_n"),
            ]
        )
    for col in METEO_COLS:
        if col in df_l1.columns:
            aggs.append(pl.col(col).mean().cast(pl.Float64).alias(f"{col}_mean"))
    for col in OPTICAL_COLS:
        g_col = f"{col}_span_gain"
        if g_col in df_l1.columns:
            aggs.append(pl.when(is_ok).then(pl.col(g_col)).otherwise(None).mean().cast(pl.Float64).alias(g_col))

    return (
        df_l1.with_columns(pl.col("date_time").dt.truncate(interval).alias("date_time"))
        .group_by("date_time")
        .agg(aggs)
        .sort("date_time")
    )


def _split_gain_segment_recursive(
    times_us: np.ndarray,
    gains: np.ndarray,
    cal_us: np.ndarray,
    step_threshold: float,
    left: int,
    right: int,
    out_breaks_us: list[int],
    min_side_samples: int = 3,
) -> None:
    """Recursively locate sustained step shifts in channel gain using local +/-3 medians."""
    n_seg = right - left
    if n_seg < 2 * min_side_samples:
        return

    best_score = -1.0
    best_idx = -1
    for i in range(left + min_side_samples, right - min_side_samples + 1):
        before = gains[max(left, i - 3) : i]
        after = gains[i : min(right, i + 3)]
        med_before = float(np.median(before))
        med_after = float(np.median(after))
        score = abs(med_after - med_before)
        if score <= step_threshold:
            continue
        # Ensure boundary points themselves match their assigned side rather than straddling a single-point split
        if abs(gains[i] - med_after) >= abs(gains[i] - med_before):
            continue
        if abs(gains[i - 1] - med_before) >= abs(gains[i - 1] - med_after):
            continue
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return

    t_lo = int(times_us[best_idx - 1])
    t_hi = int(times_us[best_idx])
    mid = (t_lo + t_hi) // 2
    in_gap_cal = cal_us[(cal_us > t_lo) & (cal_us <= t_hi)]
    if in_gap_cal.size > 0:
        # Pick the full-cal timestamp closest to the step midpoint
        chosen_brk = int(in_gap_cal[np.argmin(np.abs(in_gap_cal - mid))])
        # If the chosen cal timestamp equals t_hi itself, keep break strictly <= chosen and < t_hi
        if chosen_brk == t_hi:
            chosen_brk = mid
    else:
        chosen_brk = mid

    out_breaks_us.append(chosen_brk)
    _split_gain_segment_recursive(
        times_us, gains, cal_us, step_threshold, left, best_idx, out_breaks_us, min_side_samples=min_side_samples
    )
    _split_gain_segment_recursive(
        times_us, gains, cal_us, step_threshold, best_idx, right, out_breaks_us, min_side_samples=min_side_samples
    )


def _fit_span_gain_epochs(
    spans_df: pl.DataFrame,
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Fit independent calibration-epoch span gain factors for each optical channel."""
    cfg = config or NepheConfig()
    schema: dict[str, pl.DataType] = {
        "channel": pl.String,
        "span_epoch_id": pl.UInt32,
        "t_break_start": pl.Datetime("us"),
        "t_break_end": pl.Datetime("us"),
        "t_epoch_start": pl.Datetime("us"),
        "t_epoch_end": pl.Datetime("us"),
        "n_spans": pl.UInt32,
        "gain_median": pl.Float64,
        "gain_iqr": pl.Float64,
        "fit_method_used": pl.String,
        "slope_per_year": pl.Float64,
        "p_value": pl.Float64,
        "intercept": pl.Float64,
        "fit_anchor_time": pl.Datetime("us"),
    }
    if spans_df.is_empty():
        return pl.DataFrame(schema=schema)

    max_gap_us = int(round(cfg.span_max_gap_days * 86_400_000_000.0))

    # Forced breaks at end of firmware Span Cal (major_state=='01') episodes updating internal Cal M,
    # collapsed onto overlapping all_including_cal maintenance windows when present.
    forced_cal_breaks_us: set[int] = set()
    if cfg.force_span_break_on_cal and cfg.span_epoch_breaks is None and "major_states_present" in spans_df.columns:
        cal_bl = _load_cal_blacklist_intervals(cfg.manual_blacklist)
        cal_bl_rows = cal_bl.to_dicts() if not cal_bl.is_empty() else []
        cal_01_df = spans_df.filter(
            pl.col("major_states_present").cast(pl.String).str.contains(r"(?:^|,)01(?:,|$)")
        )
        brk_dts: list[dt.datetime] = []
        for r in cal_01_df.iter_rows(named=True):
            t_start = r.get("t_raw_start") or r.get("t_mid")
            t_end = r.get("t_raw_end") or r.get("t_mid")
            if t_end is None:
                continue
            brk_dt = t_end
            if cal_bl_rows and t_start is not None:
                matched_ends = [
                    bl["end_time"]
                    for bl in cal_bl_rows
                    if bl["end_time"] >= t_start and bl["start_time"] <= t_end
                ]
                if matched_ends:
                    brk_dt = max(matched_ends)
            brk_dts.append(brk_dt)
        if brk_dts:
            forced_cal_breaks_us = {
                int(v) for v in _to_epoch_us(pl.Series("b", brk_dts, dtype=pl.Datetime("us")))
            }

    # Global > span_max_gap_days breaks observed across all span attempts (separating no-span eras like 2014-2015)
    all_t = (
        spans_df.select(pl.coalesce([pl.col("t_mid"), pl.col("t_raw_start")]).alias("_t"))
        .filter(pl.col("_t").is_not_null())
        .sort("_t")["_t"]
    )
    all_t_us = _to_epoch_us(all_t) if not all_t.is_empty() else np.empty(0, dtype=np.int64)
    global_gap_breaks_us: list[int] = []
    for j in range(1, len(all_t_us)):
        if int(all_t_us[j] - all_t_us[j - 1]) > max_gap_us:
            has_forced = any(all_t_us[j - 1] < b < all_t_us[j] for b in forced_cal_breaks_us)
            if not has_forced:
                global_gap_breaks_us.append(int((all_t_us[j - 1] + all_t_us[j]) // 2))

    # Calibration full-cal ("01"/"02") event timestamps to refine step break placement
    cal_rows = spans_df.filter(
        pl.col("major_states_present").str.contains(r"(?:^|,)(?:01|02)(?:,|$)")
    ).select(pl.coalesce([pl.col("t_mid"), pl.col("t_raw_start")]).alias("_t")).filter(pl.col("_t").is_not_null())
    cal_us = np.sort(_to_epoch_us(cal_rows["_t"])) if not cal_rows.is_empty() else np.empty(0, dtype=np.int64)

    epoch_records: list[dict] = []
    for col in OPTICAL_COLS:
        elig_col = f"{col}_gain_eligible"
        gain_col = f"{col}_gain_factor"
        if elig_col in spans_df.columns:
            ch_df = spans_df.filter(
                pl.col(elig_col) & pl.col("t_mid").is_not_null() & pl.col(gain_col).is_not_null()
            ).sort("t_mid")
        else:
            ch_df = spans_df.filter(
                pl.col("is_usable_for_gain_fit")
                & pl.col("t_mid").is_not_null()
                & pl.col(gain_col).is_not_null()
                & (pl.col(f"{col}_rel_err").abs() <= cfg.span_gain_fit_max_abs_err)
            ).sort("t_mid")

        if cfg.span_epoch_breaks is not None:
            ch_breaks_us = sorted(
                int(_to_epoch_us(pl.Series("b", list(cfg.span_epoch_breaks), dtype=pl.Datetime("us")))[k])
                for k in range(len(cfg.span_epoch_breaks))
            )
        else:
            breaks_set: set[int] = set(global_gap_breaks_us) | forced_cal_breaks_us
            if not ch_df.is_empty():
                ch_t_us = _to_epoch_us(ch_df["t_mid"])
                ch_gains = ch_df[gain_col].to_numpy().astype(np.float64, copy=False)

                # Also break across > span_max_gap_days between consecutive eligible spans
                for j in range(1, len(ch_t_us)):
                    if int(ch_t_us[j] - ch_t_us[j - 1]) > max_gap_us:
                        # Only add if no gap/forced break already falls in (t_{j-1}, t_j)
                        has_brk = any(ch_t_us[j - 1] < b < ch_t_us[j] for b in breaks_set)
                        if not has_brk:
                            breaks_set.add(int((ch_t_us[j - 1] + ch_t_us[j]) // 2))

                ordered_gap_brks = sorted(breaks_set)
                seg_bounds = [0]
                for b in ordered_gap_brks:
                    idx_b = int(np.searchsorted(ch_t_us, b, side="right"))
                    if idx_b > seg_bounds[-1] and idx_b < len(ch_t_us):
                        seg_bounds.append(idx_b)
                seg_bounds.append(len(ch_t_us))

                step_thresh = float(cfg.span_step_threshold_bsc if col.startswith("BSC") else cfg.span_step_threshold)
                step_breaks: list[int] = []
                for s_idx in range(len(seg_bounds) - 1):
                    lo_i, hi_i = seg_bounds[s_idx], seg_bounds[s_idx + 1]
                    _split_gain_segment_recursive(
                        ch_t_us,
                        ch_gains,
                        cal_us,
                        step_thresh,
                        lo_i,
                        hi_i,
                        step_breaks,
                        min_side_samples=cfg.span_min_side_samples,
                    )
                breaks_set.update(step_breaks)
            ch_breaks_us = sorted(breaks_set)

        ch_t_us = _to_epoch_us(ch_df["t_mid"]) if not ch_df.is_empty() else np.empty(0, dtype=np.int64)
        ch_gains = ch_df[gain_col].to_numpy().astype(np.float64, copy=False) if not ch_df.is_empty() else np.empty(0, dtype=np.float64)
        ch_t_dt = ch_df["t_mid"].to_list() if not ch_df.is_empty() else []

        n_epochs = len(ch_breaks_us) + 1
        for ep_i in range(n_epochs):
            b_lo_us = ch_breaks_us[ep_i - 1] if ep_i > 0 else None
            b_hi_us = ch_breaks_us[ep_i] if ep_i < len(ch_breaks_us) else None
            b_lo_dt = dt.datetime.fromtimestamp(b_lo_us / 1e6, tz=dt.timezone.utc).replace(tzinfo=None) if b_lo_us is not None else None
            b_hi_dt = dt.datetime.fromtimestamp(b_hi_us / 1e6, tz=dt.timezone.utc).replace(tzinfo=None) if b_hi_us is not None else None

            mask = np.ones(len(ch_t_us), dtype=bool)
            if b_lo_us is not None:
                mask &= ch_t_us >= b_lo_us
            if b_hi_us is not None:
                mask &= ch_t_us < b_hi_us

            sub_t_us = ch_t_us[mask]
            sub_g = ch_gains[mask]
            sub_idx = np.flatnonzero(mask)

            if len(sub_g) == 0:
                epoch_records.append(
                    {
                        "channel": col,
                        "span_epoch_id": ep_i + 1,
                        "t_break_start": b_lo_dt,
                        "t_break_end": b_hi_dt,
                        "t_epoch_start": b_lo_dt,
                        "t_epoch_end": b_hi_dt,
                        "n_spans": 0,
                        "gain_median": 1.0,
                        "gain_iqr": 0.0,
                        "fit_method_used": "identity_no_spans",
                        "slope_per_year": 0.0,
                        "p_value": None,
                        "intercept": 1.0,
                        "fit_anchor_time": b_lo_dt,
                    }
                )
                continue

            t_ep_start = ch_t_dt[int(sub_idx[0])]
            t_ep_end = ch_t_dt[int(sub_idx[-1])]
            g_med = float(np.median(sub_g))
            g_iqr = float(np.percentile(sub_g, 75) - np.percentile(sub_g, 25))
            fit_used = "epoch_median"
            slope_yr = 0.0
            pval: float | None = None
            intercept_val = g_med

            if cfg.span_fit_method == "piecewise_linear" and len(sub_g) >= 6:
                x_yr = (sub_t_us - sub_t_us[0]).astype(np.float64) / (365.25 * 86_400_000_000.0)
                if np.ptp(x_yr) > 0:
                    reg = linregress(x_yr, sub_g)
                    if np.isfinite(reg.pvalue) and reg.pvalue < 0.05:
                        fit_used = "piecewise_linear"
                        slope_yr = float(reg.slope)
                        pval = float(reg.pvalue)
                        intercept_val = float(reg.intercept)

            epoch_records.append(
                {
                    "channel": col,
                    "span_epoch_id": ep_i + 1,
                    "t_break_start": b_lo_dt,
                    "t_break_end": b_hi_dt,
                    "t_epoch_start": t_ep_start,
                    "t_epoch_end": t_ep_end,
                    "n_spans": int(len(sub_g)),
                    "gain_median": g_med,
                    "gain_iqr": g_iqr,
                    "fit_method_used": fit_used,
                    "slope_per_year": slope_yr,
                    "p_value": pval,
                    "intercept": intercept_val,
                    "fit_anchor_time": t_ep_start,
                }
            )

    return pl.DataFrame(epoch_records, schema=schema)


def _apply_span_gain_to_l1(
    df_l1: pl.DataFrame,
    span_epochs_df: pl.DataFrame,
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Apply channel-independent epoch span gain factors to full-res or resampled L1 data."""
    cfg = config or NepheConfig()
    if df_l1.is_empty():
        return df_l1

    is_agg = any(f"{c}_mean" in df_l1.columns for c in OPTICAL_COLS)
    n_rows = df_l1.height
    t_us = _to_epoch_us(df_l1["date_time"])

    exprs: list[pl.Expr] = []
    gain_cols: list[pl.Series] = []

    for col in OPTICAL_COLS:
        has_mean = f"{col}_mean" in df_l1.columns
        has_std = f"{col}_std" in df_l1.columns
        has_raw = col in df_l1.columns
        if not (has_mean or has_raw):
            continue

        if not cfg.apply_span_gain_correction or span_epochs_df.is_empty():
            gains = np.ones(n_rows, dtype=np.float64)
        else:
            ep_ch = span_epochs_df.filter(pl.col("channel") == col).sort("span_epoch_id")
            if ep_ch.is_empty():
                gains = np.ones(n_rows, dtype=np.float64)
            else:
                ep_rows = ep_ch.to_dicts()
                brk_ends = [r["t_break_end"] for r in ep_rows[:-1]]
                if brk_ends and all(b is not None for b in brk_ends):
                    brk_us = _to_epoch_us(pl.Series("be", brk_ends, dtype=pl.Datetime("us")))
                    ep_idx = np.searchsorted(brk_us, t_us, side="right")
                else:
                    ep_idx = np.zeros(n_rows, dtype=np.int64)

                gains = np.ones(n_rows, dtype=np.float64)
                for k, row in enumerate(ep_rows):
                    mask = ep_idx == k
                    if not np.any(mask):
                        continue
                    if row["fit_method_used"] == "piecewise_linear" and row["fit_anchor_time"] is not None:
                        anchor_us = int(row["fit_anchor_time"].timestamp() * 1_000_000) if row["fit_anchor_time"].tzinfo else int(_to_epoch_us(pl.Series("a", [row["fit_anchor_time"]], dtype=pl.Datetime("us")))[0])
                        t_min_us = int(_to_epoch_us(pl.Series("lo", [row["t_epoch_start"]], dtype=pl.Datetime("us")))[0]) if row["t_epoch_start"] is not None else int(t_us[mask].min())
                        t_max_us = int(_to_epoch_us(pl.Series("hi", [row["t_epoch_end"]], dtype=pl.Datetime("us")))[0]) if row["t_epoch_end"] is not None else int(t_us[mask].max())
                        t_clamped = np.clip(t_us[mask], t_min_us, t_max_us)
                        x_yr = (t_clamped - anchor_us).astype(np.float64) / (365.25 * 86_400_000_000.0)
                        gains[mask] = row["intercept"] + row["slope_per_year"] * x_yr
                    else:
                        gains[mask] = float(row["gain_median"])

        gain_series = pl.Series(f"{col}_span_gain", gains, dtype=pl.Float64)
        gain_cols.append(gain_series)
        if is_agg and has_mean:
            exprs.append((pl.col(f"{col}_mean") * pl.col(f"{col}_span_gain")).alias(f"{col}_mean"))
            if has_std:
                exprs.append((pl.col(f"{col}_std") * pl.col(f"{col}_span_gain")).alias(f"{col}_std"))
        elif has_raw:
            exprs.append((pl.col(col) * pl.col(f"{col}_span_gain")).alias(col))

    out = df_l1.with_columns(gain_cols)
    if exprs:
        out = out.with_columns(exprs)
    return out


def _safe_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    need_bytes = src.stat().st_size
    free_bytes = shutil.disk_usage(dst.anchor).free
    if need_bytes + 30 * 1024 * 1024 > free_bytes:
        raise OSError(
            f"Insufficient disk space on {dst.anchor} for {dst.name}: "
            f"need {need_bytes / 1e6:.1f} MB, free {free_bytes / 1e6:.1f} MB"
        )
    shutil.copy2(src, dst)
    return dst


def process_aurora_l0_to_l1(
    l0_parquet_path: str | Path,
    output_dir: str | Path | None = None,
    config: NepheConfig | None = None,
    *,
    zeros_df: pl.DataFrame | None = None,
    write_l1_parquets: bool = True,
) -> NepheWorkflowResult:
    """Run Aurora 3000 L0-to-L1 Zero Check QC, Span Check QC, and calibration.

    When ``write_l1_parquets=False`` (or ``output_dir is None``), lazily
    extracts ``zeros_df``, ``regime_breaks``, ``spans_df``, and ``span_epochs_df``
    without writing full-resolution L1 Parquets. Otherwise streams the L0
    archive row-group by row-group to subtract segmented zero baselines and apply
    piecewise span gain corrections (Mm^-1).

    Parameters
    ----------
    l0_parquet_path : str or pathlib.Path
        Path to the raw/L0 Aurora 3000 Parquet archive.
    output_dir : str, pathlib.Path, or None, optional
        Output directory for ``Aurora_L1_zero_corrected.parquet``,
        ``Aurora_L1_1h.parquet``, and optional ``Aurora_L1_1min.parquet``.
    config : NepheConfig or None, optional
        Zero/span QC criteria, regime gap limits, and span-gain parameters.
    zeros_df : polars.DataFrame or None, optional
        Optional pre-computed Zero Check catalog bypassing L0 zero extraction.
    write_l1_parquets : bool, optional
        Stream and persist L1 Parquet outputs when ``output_dir`` is given.

    Returns
    -------
    NepheWorkflowResult
        Catalogs, calibration epochs, optional L1 DataFrames, and audit metrics.
    """
    cfg = config or NepheConfig()
    l0_path = Path(l0_parquet_path)
    lf_l0 = pl.scan_parquet(l0_path)

    zeros = zeros_df if zeros_df is not None else _extract_zero_events(lf_l0, cfg)
    regime_breaks = _detect_regime_boundaries(lf_l0, cfg)
    spans = _extract_span_events(lf_l0, zeros, cfg)
    span_epochs = _fit_span_gain_epochs(spans, cfg)

    audit: dict = {
        "zero_events_total": int(zeros.height),
        "zero_events_valid": int(zeros["is_valid_zero"].sum()) if not zeros.is_empty() else 0,
        "span_events_total": int(spans.height),
        "span_events_valid": int(spans["is_valid_span"].sum()) if not spans.is_empty() else 0,
        "span_events_usable_for_gain_fit": int(spans["is_usable_for_gain_fit"].sum()) if not spans.is_empty() else 0,
        "span_epochs_total": int(span_epochs.height),
        "regime_breaks_count": len(regime_breaks),
        "regime_count": len(regime_breaks) + 1,
    }

    if not write_l1_parquets or output_dir is None:
        return NepheWorkflowResult(
            zeros_df=zeros,
            spans_df=spans,
            regime_breaks=regime_breaks,
            span_epochs_df=span_epochs,
            audit=audit,
        )

    import pyarrow as pa
    import pyarrow.parquet as pq

    l1_cols = [
        ("date_time", pa.timestamp("us")),
        ("aurora_date_time", pa.timestamp("us")),
        ("SCA635", pa.float64()),
        ("SCA525", pa.float64()),
        ("SCA450", pa.float64()),
        ("BSC635", pa.float64()),
        ("BSC525", pa.float64()),
        ("BSC450", pa.float64()),
        ("T_sample", pa.float64()),
        ("T_enclosure", pa.float64()),
        ("RH", pa.float64()),
        ("P", pa.float64()),
        ("major_state", pa.string()),
        ("DIO_state", pa.string()),
        ("nearest_zero_hours", pa.float64()),
        ("l1_qc_flag", pa.int16()),
    ]
    if cfg.apply_span_gain_correction:
        l1_cols.extend((f"{col}_span_gain", pa.float64()) for col in OPTICAL_COLS)
    l1_schema = pa.schema(l1_cols)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="aurora_l1_"))
    tmp_full = tmp_dir / "Aurora_L1_zero_corrected.parquet"
    tmp_1min = tmp_dir / "Aurora_L1_1min.parquet"
    tmp_1h = tmp_dir / "Aurora_L1_1h.parquet"

    pf = pq.ParquetFile(l0_path)
    full_writer = pq.ParquetWriter(str(tmp_full), l1_schema, compression="zstd", compression_level=3)
    chunks_1min: list[pl.DataFrame] = []
    chunks_1h: list[pl.DataFrame] = []
    pending_l1: pl.DataFrame | None = None
    qc_counts: Counter = Counter()

    try:
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx)
            df_l0 = pl.from_arrow(tbl)
            del tbl

            df_l1 = _apply_zero_correction_batch(df_l0, zeros, regime_breaks, cfg)
            del df_l0
            if cfg.apply_span_gain_correction:
                df_l1 = _apply_span_gain_to_l1(df_l1, span_epochs, cfg)

            for r in df_l1.group_by("l1_qc_flag").len().iter_rows(named=True):
                qc_counts[int(r["l1_qc_flag"])] += int(r["len"])

            full_tbl = df_l1.select([f.name for f in l1_schema]).to_arrow().cast(l1_schema)
            full_writer.write_table(full_tbl)
            del full_tbl

            combined = pl.concat([pending_l1, df_l1]) if pending_l1 is not None else df_l1
            last_hr = combined["date_time"][-1].replace(minute=0, second=0, microsecond=0)
            ready = combined.filter(pl.col("date_time") < last_hr)
            pending_l1 = combined.filter(pl.col("date_time") >= last_hr)
            del df_l1, combined

            if not ready.is_empty():
                if cfg.write_l1_1min:
                    chunks_1min.append(_resample_l1_batch(ready, interval="1m"))
                chunks_1h.append(_resample_l1_batch(ready, interval="1h"))
            del ready

        if pending_l1 is not None and not pending_l1.is_empty():
            if cfg.write_l1_1min:
                chunks_1min.append(_resample_l1_batch(pending_l1, interval="1m"))
            chunks_1h.append(_resample_l1_batch(pending_l1, interval="1h"))
            del pending_l1
    finally:
        full_writer.close()
        gc.collect()

    df_1h = pl.concat(chunks_1h).sort("date_time") if chunks_1h else pl.DataFrame()
    df_1h.write_parquet(tmp_1h, compression="zstd", compression_level=3)
    _safe_copy(tmp_full, out_dir / tmp_full.name)
    _safe_copy(tmp_1h, out_dir / tmp_1h.name)

    df_1min: pl.DataFrame | None = None
    if cfg.write_l1_1min:
        df_1min = pl.concat(chunks_1min).sort("date_time") if chunks_1min else pl.DataFrame()
        df_1min.write_parquet(tmp_1min, compression="zstd", compression_level=3)
        _safe_copy(tmp_1min, out_dir / tmp_1min.name)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    audit["l1_qc_flag_counts"] = {str(k): int(v) for k, v in sorted(qc_counts.items())}
    audit["l1_1min_rows"] = int(df_1min.height) if df_1min is not None else 0
    audit["l1_1h_rows"] = int(df_1h.height)

    return NepheWorkflowResult(
        zeros_df=zeros,
        spans_df=spans,
        regime_breaks=regime_breaks,
        span_epochs_df=span_epochs,
        l1_1min=df_1min,
        l1_1h=df_1h,
        audit=audit,
    )


def _sae_pair_expr(
    w1: int,
    w2: int,
    sca1_col: str,
    sca2_col: str,
    min_sca: float,
    *,
    strict_positive: bool = False,
) -> pl.Expr:
    ln_ratio = math.log(w1 / w2)
    sca1_ok = (pl.col(sca1_col) > min_sca) if strict_positive else (pl.col(sca1_col) >= min_sca)
    sca2_ok = (pl.col(sca2_col) > min_sca) if strict_positive else (pl.col(sca2_col) >= min_sca)
    valid = (
        pl.col(sca1_col).is_not_null()
        & pl.col(sca2_col).is_not_null()
        & pl.col(sca1_col).is_finite()
        & pl.col(sca2_col).is_finite()
        & sca1_ok
        & sca2_ok
    )
    return pl.when(valid).then(-((pl.col(sca1_col) / pl.col(sca2_col)).log()) / ln_ratio).otherwise(None).cast(pl.Float64)


def process_aurora_l1_to_l2(
    df_l1_1h: pl.DataFrame,
    config: NepheConfig | None = None,
) -> pl.DataFrame:
    """Apply Muller et al. (2011) no-cut truncation and backscatter corrections.

    Implements Table 3a and Table 3b (no-cut) parameterizations on hourly L1
    Aurora 3000 means (Mm^-1):

    - Direct pairwise uncorrected SAE where sample coverage satisfies
      ``min_hourly_ambient_samples`` and both channels meet ``min_sca_for_sae``.
    - Rayleigh/CO2 leak flagging (``sae_raw > rayleigh_leak_sae_threshold``),
      excluding flagged hours from centered rolling SAE fallback pools.
    - Hierarchical SAE fallback clamped to ``config.sae_clamp`` to evaluate
      ``C_ts = max(1.0, a + b * sae_eff)`` and constant ``C_bs`` factors.
    - Lower physical bound masking (``post_l2_min_limit``), shutter-stick
      ``flag_bsc_gt_sca`` tagging (preserving ``BSC*_L2`` while masking
      ``BSF_*`` and ``g_*``), derived ``SAE_L2_*``, ``BSF_*``,
      asymmetry parameter ``g_*``, and integer ``l2_qc_flag``.

    Parameters
    ----------
    df_l1_1h : polars.DataFrame
        Hourly Aurora 3000 L1 DataFrame containing ``date_time``,
        ``SCA*_mean``, ``BSC*_mean`` (Mm^-1), ``RH_mean`` (%), and coverage.
    config : NepheConfig or None, optional
        Truncation, fallback SAE, humidity, and physical bound parameters.

    Returns
    -------
    polars.DataFrame
        Hourly L2 Aurora 3000 DataFrame with truncation-corrected scattering
        and backscattering (Mm^-1) and diagnostic QC fields.
    """
    cfg = config or NepheConfig()
    if df_l1_1h.is_empty():
        empty_cols: dict[str, pl.DataType] = {
            "date_time": pl.Datetime("us"),
            "is_rayleigh_leak_suspect": pl.Boolean,
            "sae_raw_450_525": pl.Float64,
            "sae_raw_450_635": pl.Float64,
            "sae_raw_525_635": pl.Float64,
            "sae_eff_450": pl.Float64,
            "sae_eff_525": pl.Float64,
            "sae_eff_635": pl.Float64,
            "sae_source_525": pl.String,
            "C_ts_450": pl.Float64,
            "C_ts_525": pl.Float64,
            "C_ts_635": pl.Float64,
            "C_bs_450": pl.Float64,
            "C_bs_525": pl.Float64,
            "C_bs_635": pl.Float64,
        }
        for wl in (635, 525, 450):
            empty_cols[f"SCA{wl}_L2"] = pl.Float64
            empty_cols[f"BSC{wl}_L2"] = pl.Float64
        for wl in (635, 525, 450):
            empty_cols[f"SAE_L2_450_525"] = pl.Float64
            empty_cols[f"SAE_L2_450_635"] = pl.Float64
            empty_cols[f"SAE_L2_525_635"] = pl.Float64
            empty_cols[f"BSF_{wl}"] = pl.Float64
            empty_cols[f"g_{wl}"] = pl.Float64
        empty_cols["l2_qc_flag"] = pl.Int16
        empty_cols["flag_bsc_gt_sca"] = pl.Boolean
        return pl.DataFrame(schema=empty_cols)

    if "date_time" not in df_l1_1h.columns:
        raise ValueError("process_aurora_l1_to_l2 requires 'date_time' column")

    df = df_l1_1h.sort("date_time")
    cov_expr = (
        (pl.col("n_valid_ambient") >= cfg.min_hourly_ambient_samples)
        if "n_valid_ambient" in df.columns
        else pl.lit(True)
    )
    df = df.with_columns(cov_expr.alias("_cov_ok"))

    # Direct pairwise uncorrected SAE (masked to null when coverage invalid)
    pair_specs = ((450, 525), (450, 635), (525, 635))
    df = df.with_columns(
        [
            pl.when(pl.col("_cov_ok"))
            .then(_sae_pair_expr(w1, w2, f"SCA{w1}_mean", f"SCA{w2}_mean", cfg.min_sca_for_sae))
            .otherwise(None)
            .alias(f"sae_raw_{w1}_{w2}")
            for w1, w2 in pair_specs
        ]
    )

    # Rayleigh / CO2 leak anomaly diagnostic: guard at high scattering (>= min_sca_for_rayleigh_leak)
    # so low-signal background noise below 1.0 Mm^-1 never false-triggers Rayleigh leak flagging.
    leak_min_sca = float(cfg.min_sca_for_rayleigh_leak)
    leak_450_525 = (
        pl.col("_cov_ok")
        & (_sae_pair_expr(450, 525, "SCA450_mean", "SCA525_mean", leak_min_sca) > cfg.rayleigh_leak_sae_threshold)
    )
    leak_525_635 = (
        pl.col("_cov_ok")
        & (_sae_pair_expr(525, 635, "SCA525_mean", "SCA635_mean", leak_min_sca) > cfg.rayleigh_leak_sae_threshold)
    )
    df = df.with_columns(
        (leak_450_525 | leak_525_635)
        .fill_null(False)
        .alias("is_rayleigh_leak_suspect")
    )

    # Prepare clean (non-Rayleigh-leak) candidate SAE per wavelength for centered 168h rolling median fallback
    cand_450 = pl.when(~pl.col("is_rayleigh_leak_suspect")).then(pl.col("sae_raw_450_525")).otherwise(None)
    cand_525 = (
        pl.when(~pl.col("is_rayleigh_leak_suspect"))
        .then(pl.coalesce([pl.col("sae_raw_450_635"), pl.col("sae_raw_450_525")]))
        .otherwise(None)
    )
    cand_635 = (
        pl.when(~pl.col("is_rayleigh_leak_suspect"))
        .then(pl.coalesce([pl.col("sae_raw_525_635"), pl.col("sae_raw_450_525")]))
        .otherwise(None)
    )
    df = df.with_columns(
        [
            cand_450.alias("_pool_450"),
            cand_525.alias("_pool_525"),
            cand_635.alias("_pool_635"),
        ]
    )

    half_min = int(round(cfg.sae_fallback_window_hours * 30))
    roll_df = df.rolling(
        index_column="date_time",
        period=f"{cfg.sae_fallback_window_hours}h",
        offset=f"-{half_min}m",
        closed="both",
    ).agg(
        [
            pl.col("_pool_450").median().alias("_roll_450"),
            pl.col("_pool_525").median().alias("_roll_525"),
            pl.col("_pool_635").median().alias("_roll_635"),
        ]
    )
    df = df.with_columns([roll_df["_roll_450"], roll_df["_roll_525"], roll_df["_roll_635"]])

    # Direct raw SAE (including direct leak hours themselves before clamping) & hierarchical fallbacks
    sca635_missing = (
        pl.col("SCA635_mean").is_null()
        | (~pl.col("SCA635_mean").is_finite())
        | (pl.col("SCA635_mean") < cfg.min_sca_for_sae)
    )
    fallback_450_525_525 = pl.when(sca635_missing & (~pl.col("is_rayleigh_leak_suspect"))).then(pl.col("sae_raw_450_525")).otherwise(None)
    fallback_450_525_635 = pl.when(sca635_missing & (~pl.col("is_rayleigh_leak_suspect"))).then(pl.col("sae_raw_450_525")).otherwise(None)

    raw_eff_450 = pl.coalesce([pl.col("sae_raw_450_525"), pl.col("_roll_450"), pl.lit(cfg.default_sae, dtype=pl.Float64)])
    raw_eff_525 = pl.coalesce([pl.col("sae_raw_450_635"), fallback_450_525_525, pl.col("_roll_525"), pl.lit(cfg.default_sae, dtype=pl.Float64)])
    raw_eff_635 = pl.coalesce([pl.col("sae_raw_525_635"), fallback_450_525_635, pl.col("_roll_635"), pl.lit(cfg.default_sae, dtype=pl.Float64)])

    src_525_expr = (
        pl.when(~pl.col("_cov_ok"))
        .then(None)
        .when(pl.col("sae_raw_450_635").is_not_null())
        .then(pl.lit("direct"))
        .when(fallback_450_525_525.is_not_null())
        .then(pl.lit("fallback_450_525"))
        .when(pl.col("_roll_525").is_not_null())
        .then(pl.lit("rolling_median"))
        .otherwise(pl.lit("default"))
        .alias("sae_source_525")
    )

    sae_lo, sae_hi = float(cfg.sae_clamp[0]), float(cfg.sae_clamp[1])
    df = df.with_columns(
        [
            pl.when(pl.col("_cov_ok")).then(raw_eff_450.clip(sae_lo, sae_hi)).otherwise(None).cast(pl.Float64).alias("sae_eff_450"),
            pl.when(pl.col("_cov_ok")).then(raw_eff_525.clip(sae_lo, sae_hi)).otherwise(None).cast(pl.Float64).alias("sae_eff_525"),
            pl.when(pl.col("_cov_ok")).then(raw_eff_635.clip(sae_lo, sae_hi)).otherwise(None).cast(pl.Float64).alias("sae_eff_635"),
            src_525_expr,
        ]
    ).drop(["_pool_450", "_pool_525", "_pool_635", "_roll_450", "_roll_525", "_roll_635"])

    # Compute truncation factors C_ts (Table 3b no_cut, >= 1.0 floor) & C_bs (Table 3a no_cut)
    factor_exprs: list[pl.Expr] = []
    for wl in (450, 525, 635):
        a = float(MULLER2011_NO_CUT_TS[wl]["a"])
        b = float(MULLER2011_NO_CUT_TS[wl]["b"])
        c_bs = float(MULLER2011_NO_CUT_BS[wl]) if cfg.backscatter_corr == "muller2011" else 1.0
        factor_exprs.extend(
            [
                pl.when(pl.col("_cov_ok"))
                .then(pl.max_horizontal(pl.lit(1.0), pl.lit(a) + pl.lit(b) * pl.col(f"sae_eff_{wl}")))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"C_ts_{wl}"),
                pl.when(pl.col("_cov_ok"))
                .then(pl.lit(c_bs, dtype=pl.Float64))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"C_bs_{wl}"),
            ]
        )
    df = df.with_columns(factor_exprs)

    # Apply truncation factors to scattering & backscattering (means and optional stds)
    l2_raw_exprs: list[pl.Expr] = []
    for wl in (635, 525, 450):
        l2_raw_exprs.append(
            pl.when(pl.col("_cov_ok"))
            .then(pl.col(f"SCA{wl}_mean") * pl.col(f"C_ts_{wl}"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias(f"SCA{wl}_L2")
        )
        if f"SCA{wl}_std" in df.columns:
            l2_raw_exprs.append(
                pl.when(pl.col("_cov_ok"))
                .then(pl.col(f"SCA{wl}_std") * pl.col(f"C_ts_{wl}"))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"SCA{wl}_L2_std")
            )
        l2_raw_exprs.append(
            pl.when(pl.col("_cov_ok"))
            .then(pl.col(f"BSC{wl}_mean") * pl.col(f"C_bs_{wl}"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias(f"BSC{wl}_L2")
        )
        if f"BSC{wl}_std" in df.columns:
            l2_raw_exprs.append(
                pl.when(pl.col("_cov_ok"))
                .then(pl.col(f"BSC{wl}_std") * pl.col(f"C_bs_{wl}"))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"BSC{wl}_L2_std")
            )
    df = df.with_columns(l2_raw_exprs)

    # Lower physical bound screening: null below post_l2_min_limit and mark flag 999
    if cfg.post_l2_min_limit is not None:
        l2_val_cols = [f"SCA{wl}_L2" for wl in (635, 525, 450)] + [f"BSC{wl}_L2" for wl in (635, 525, 450)]
        below_min_expr = pl.any_horizontal(
            [pl.col(c).is_not_null() & (pl.col(c) < cfg.post_l2_min_limit) for c in l2_val_cols]
        )
        df = df.with_columns(below_min_expr.alias("_below_min"))

        mask_oob_exprs: list[pl.Expr] = []
        for wl in (635, 525, 450):
            for prefix in ("SCA", "BSC"):
                vc = f"{prefix}{wl}_L2"
                mask_oob_exprs.append(
                    pl.when(pl.col(vc).is_not_null() & (pl.col(vc) >= cfg.post_l2_min_limit))
                    .then(pl.col(vc))
                    .otherwise(None)
                    .alias(vc)
                )
                sc = f"{vc}_std"
                if sc in df.columns:
                    mask_oob_exprs.append(
                        pl.when(pl.col(vc).is_not_null() & (pl.col(vc) >= cfg.post_l2_min_limit))
                        .then(pl.col(sc))
                        .otherwise(None)
                        .alias(sc)
                    )
        df = df.with_columns(mask_oob_exprs)
    else:
        df = df.with_columns(pl.lit(False).alias("_below_min"))

    # Deterministic L2 Backscatter Shutter-Stick QC: preserve BSC*_L2 for audit while masking BSF/g
    tol = float(cfg.bsc_gt_sca_tolerance)
    bsc_gt_sca_expr = pl.any_horizontal(
        [
            pl.col(f"BSC{wl}_L2").is_not_null()
            & pl.col(f"SCA{wl}_L2").is_not_null()
            & (pl.col(f"BSC{wl}_L2") > pl.col(f"SCA{wl}_L2") + tol)
            for wl in (450, 525, 635)
        ]
    ).fill_null(False)
    df = df.with_columns(bsc_gt_sca_expr.alias("flag_bsc_gt_sca"))

    # Derived L2 SAE (> 0.0 unclipped), unclipped BSF (SCA > 0.0, ~flag_bsc_gt_sca), and g (0 <= BSF <= 0.6)
    df = df.with_columns(
        [
            _sae_pair_expr(450, 525, "SCA450_L2", "SCA525_L2", 0.0, strict_positive=True).alias("SAE_L2_450_525"),
            _sae_pair_expr(450, 635, "SCA450_L2", "SCA635_L2", 0.0, strict_positive=True).alias("SAE_L2_450_635"),
            _sae_pair_expr(525, 635, "SCA525_L2", "SCA635_L2", 0.0, strict_positive=True).alias("SAE_L2_525_635"),
        ]
    )

    bsf_exprs: list[pl.Expr] = []
    for wl in (635, 525, 450):
        raw_b = pl.col(f"BSC{wl}_L2") / pl.col(f"SCA{wl}_L2")
        b_ok = (
            (~pl.col("flag_bsc_gt_sca"))
            & pl.col(f"SCA{wl}_L2").is_not_null()
            & pl.col(f"BSC{wl}_L2").is_not_null()
            & pl.col(f"SCA{wl}_L2").is_finite()
            & pl.col(f"BSC{wl}_L2").is_finite()
            & (pl.col(f"SCA{wl}_L2") > 0.0)
        )
        bsf_exprs.append(pl.when(b_ok).then(raw_b).otherwise(None).cast(pl.Float64).alias(f"BSF_{wl}"))
    df = df.with_columns(bsf_exprs)

    g_exprs: list[pl.Expr] = []
    # Andrews et al. (2006) cubic fit relating hemispheric BSF to asymmetry g (defined on [0.0, 0.6]).
    for wl in (635, 525, 450):
        b = pl.col(f"BSF_{wl}")
        g_ok = b.is_not_null() & b.is_finite() & b.is_between(0.0, 0.6, closed="both")
        g_val = -7.143889 * (b ** 3) + 7.464439 * (b ** 2) - 3.96356 * b + 0.9893
        g_exprs.append(
            pl.when(g_ok).then(g_val).otherwise(None).cast(pl.Float64).alias(f"g_{wl}")
        )
    df = df.with_columns(g_exprs)

    high_rh_expr = (
        (pl.col("RH_mean") > cfg.rh_flag_threshold).fill_null(False)
        if "RH_mean" in df.columns
        else pl.lit(False)
    )
    qc_flag_expr = (
        pl.when(~pl.col("_cov_ok"))
        .then(pl.lit(QC_L2_LOW_COVERAGE, dtype=pl.Int16))
        .when(pl.col("_below_min"))
        .then(pl.lit(QC_L2_OUT_OF_BOUNDS, dtype=pl.Int16))
        .when(high_rh_expr)
        .then(pl.lit(QC_L2_HIGH_RH, dtype=pl.Int16))
        .otherwise(pl.lit(QC_L2_VALID, dtype=pl.Int16))
        .alias("l2_qc_flag")
    )

    return df.with_columns(qc_flag_expr).drop(["_cov_ok", "_below_min"])


def run_aurora_workflow(
    l0_parquet_path: str | Path,
    output_dir: str | Path | None = None,
    config: NepheConfig | None = None,
    *,
    zeros_df: pl.DataFrame | None = None,
    write_l1_parquets: bool = True,
    run_l2: bool = False,
) -> NepheWorkflowResult:
    """Orchestrate Aurora 3000 L0-to-L1 calibration and optional L2 truncation.

    Parameters
    ----------
    l0_parquet_path : str or pathlib.Path
        Path to the Aurora 3000 L0 Parquet dataset.
    output_dir : str, pathlib.Path, or None, optional
        Directory for exporting L1 and optional ``Aurora_L2_1h.parquet`` files.
    config : NepheConfig or None, optional
        Configuration governing L0-to-L1 QC and L1-to-L2 truncation.
    zeros_df : polars.DataFrame or None, optional
        Optional pre-extracted Zero Check catalog.
    write_l1_parquets : bool, optional
        Write streamed L1 Parquets when ``output_dir`` is specified.
    run_l2 : bool, optional
        Also execute :func:`process_aurora_l1_to_l2` on the hourly L1 table.

    Returns
    -------
    NepheWorkflowResult
        Workflow container populated with L1 catalogs/tables and optional ``l2_1h``.
    """
    cfg = config or NepheConfig()
    res = process_aurora_l0_to_l1(
        l0_parquet_path,
        output_dir=output_dir,
        config=cfg,
        zeros_df=zeros_df,
        write_l1_parquets=write_l1_parquets,
    )
    if run_l2:
        if res.l1_1h is None:
            raise ValueError("L1 hourly DataFrame is required when run_l2=True (enable write_l1_parquets=True)")
        res.l2_1h = process_aurora_l1_to_l2(res.l1_1h, cfg)
        res.audit["l2_1h_rows"] = int(res.l2_1h.height)
        res.audit["l2_qc_flag_counts"] = {
            str(r["l2_qc_flag"]): int(r["len"])
            for r in res.l2_1h.group_by("l2_qc_flag").len().sort("l2_qc_flag").iter_rows(named=True)
        }
        if output_dir is not None:
            tmp_dir = Path(tempfile.mkdtemp(prefix="aurora_l2_"))
            tmp_l2 = tmp_dir / "Aurora_L2_1h.parquet"
            res.l2_1h.write_parquet(tmp_l2, compression="zstd", compression_level=3)
            _safe_copy(tmp_l2, Path(output_dir) / "Aurora_L2_1h.parquet")
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return res
