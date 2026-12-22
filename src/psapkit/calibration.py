"""Customizable piecewise linear PSAP sample flow-rate calibration.

Applies time-dependent linear flow regressions to correct raw rotameter/mass
flowmeter readings (``flow_lpm`` in L/min) and scales raw and loading-corrected
absorption coefficients (Mm^-1) by the ratio ``fq = flow_lpm / flow_lpm_q_corrected``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import polars as pl

from .pipeline import _save


@dataclass(frozen=True)
class FlowSegment:
    """Single piecewise linear flow-calibration segment with optional drift.

    Computes calibrated flow ``q_true`` [L/min] from raw ``flow_lpm`` as
    ``(slope + slope_per_day * nd) * flow_lpm + (intercept + intercept_per_day * nd)``,
    where ``nd`` is elapsed days since ``reference_time``.

    Attributes
    ----------
    start_time : datetime.datetime
        Inclusive UTC start timestamp when this calibration regime takes effect.
    slope : float
        Baseline multiplicative slope (dimensionless) at ``reference_time``.
    intercept : float
        Baseline additive intercept (L/min) at ``reference_time``.
    slope_per_day : float, optional
        Linear temporal drift rate of ``slope`` (day^-1).
    intercept_per_day : float, optional
        Linear temporal drift rate of ``intercept`` (L/min/day).
    reference_time : datetime.datetime, optional
        Origin timestamp for computing elapsed calibration days.
    """

    start_time: datetime
    slope: float
    intercept: float
    slope_per_day: float = 0.0
    intercept_per_day: float = 0.0
    reference_time: datetime = datetime(2007, 9, 29)


@dataclass(frozen=True)
class FlowCalibrationConfig:
    """Configuration controlling PSAP flow-rate calibration and ``fq`` scaling.

    Attributes
    ----------
    segments : tuple of FlowSegment, optional
        Ordered calibration regimes applied piecewise by ``timestamp``.
    factor : float or None, optional
        Constant calibration factor ``fq`` used instead of ``segments``.
    enabled : bool, optional
        Whether flow calibration is active; when ``False``, ``fq = 1.0``.
    regime : str, optional
        Named calibration fit regime (``"gt05"`` or ``"all"``).
    """

    segments: tuple[FlowSegment, ...] = field(default_factory=tuple)
    factor: float | None = None
    enabled: bool = True
    regime: str = "gt05"

    @classmethod
    def disabled(cls) -> "FlowCalibrationConfig":
        """Return a pass-through flow configuration with unity scaling (``fq = 1.0``).

        Returns
        -------
        FlowCalibrationConfig
            Configuration with ``enabled=False``.
        """
        return cls(enabled=False)

    @classmethod
    def dome_c_default(cls, regime: str = "gt05") -> "FlowCalibrationConfig":
        """Return the four-segment Dome C PSAP flow-calibration preset.

        Covers operational epochs starting 2007-09-29 (Period 1, N=29 linear
        fit), 2013-11-15 (gap hold frozen at Period 1 endpoint NDays=2239.0
        through 2016-05-15 without extrapolation), 2016-05-16 (Period 2,
        N=28 cleaned TSI 4140 VOL fit), and 2018-12-08 (Period 3, N=103
        cleaned PSAP S/N 99 fit), all referenced to 2007-09-29.

        Parameters
        ----------
        regime : {'gt05', 'all'}, optional
            Regression fit subset: ``'gt05'`` restricts calibration fits to
            nominal flows > 0.5 L/min (default); ``'all'`` uses all points.

        Returns
        -------
        FlowCalibrationConfig
            Configured instance containing the four Dome C :class:`FlowSegment`
            epochs.
        """
        if regime not in {"gt05", "all"}:
            raise ValueError("regime must be 'gt05' or 'all'")
        if regime == "gt05":
            # Segment 2 holds Segment 1 evaluated at NDays = 2239.0 (2013-11-15).
            p1_hold_slope = -8.460121e-5 * 2239.0 + 0.996529
            p1_hold_intercept = -1.026721e-5 * 2239.0 + 0.254283
            coefficients = (
                (0.996529, 0.254283, -8.460121e-5, -1.026721e-5),
                (p1_hold_slope, p1_hold_intercept, 0.0, 0.0),
                (0.257567, 0.553518, 1.776495e-4, -9.579547e-5),
                (0.822336, 0.133159, 2.030047e-5, -2.328770e-5),
            )
        else:
            p1_hold_slope = -7.189987e-5 * 2239.0 + 1.021379
            p1_hold_intercept = -2.477366e-5 * 2239.0 + 0.207125
            coefficients = (
                (1.021379, 0.207125, -7.189987e-5, -2.477366e-5),
                (p1_hold_slope, p1_hold_intercept, 0.0, 0.0),
                (0.414092, 0.316252, 1.454000e-4, -4.658667e-5),
                (0.839967, 0.075116, 2.060029e-5, -1.748268e-5),
            )
        starts = (
            datetime(2007, 9, 29),
            datetime(2013, 11, 15),
            datetime(2016, 5, 16),
            datetime(2018, 12, 8),
        )
        segments = tuple(
            FlowSegment(start, slope, intercept, slope_day, intercept_day)
            for start, (slope, intercept, slope_day, intercept_day) in zip(starts, coefficients)
        )
        return cls(segments=segments, regime=regime)


def apply_flow_calibration(df: pl.DataFrame, config: FlowCalibrationConfig) -> pl.DataFrame:
    """Calibrate PSAP sample flow rate and scale absorption coefficients by ``fq``.

    Derives calibrated flow ``flow_lpm_q_corrected`` (L/min) and the flow
    correction ratio ``fq = flow_lpm / flow_lpm_q_corrected``, then multiplies
    present ``sigma_0_*`` and ``sigma_b1999_nsc_*`` columns (Mm^-1) by ``fq`` to
    create ``*_q_corrected`` outputs.

    Parameters
    ----------
    df : polars.DataFrame
        Input L1 or L1.5 DataFrame containing ``timestamp`` and ``flow_lpm``
        (L/min).
    config : FlowCalibrationConfig
        Piecewise segment, constant factor, or disabled flow configuration.

    Returns
    -------
    polars.DataFrame
        DataFrame augmented with ``q_corrected``, ``flow_lpm_q_corrected``,
        ``fq``, and flow-corrected absorption coefficient columns.
    """
    if df.is_empty() and ("flow_lpm" not in df.columns or "timestamp" not in df.columns):
        return df.with_columns(
            pl.Series("q_corrected", [], dtype=pl.Float64),
            pl.Series("flow_lpm_q_corrected", [], dtype=pl.Float64),
            pl.Series("fq", [], dtype=pl.Float64),
        )
    if "flow_lpm" not in df.columns or "timestamp" not in df.columns:
        raise ValueError("Flow calibration requires timestamp and flow_lpm")
    if not config.enabled:
        fq = pl.lit(1.0)
        qtrue = pl.col("flow_lpm").cast(pl.Float64)
    elif config.factor is not None:
        fq = pl.lit(float(config.factor))
        qtrue = pl.col("flow_lpm").cast(pl.Float64) / fq
    elif config.segments:
        expr = None
        # Evaluate latest segment start first so nested when/then matches latest epoch.
        for segment in sorted(config.segments, key=lambda s: s.start_time, reverse=True):
            days = (pl.col("timestamp") - pl.lit(segment.reference_time)).dt.total_seconds() / 86400
            slope = segment.slope + segment.slope_per_day * days
            intercept = segment.intercept + segment.intercept_per_day * days
            value = slope * pl.col("flow_lpm") + intercept
            condition = pl.col("timestamp") >= pl.lit(segment.start_time)
            expr = pl.when(condition).then(value) if expr is None else expr.when(condition).then(value)
        qtrue = expr.otherwise(pl.col("flow_lpm").cast(pl.Float64))
        fq = (
            pl.when(
                (pl.col("flow_lpm") > 0)
                & (qtrue > 0)
                & pl.col("flow_lpm").is_finite()
                & qtrue.is_finite()
            )
            .then(pl.col("flow_lpm") / qtrue)
            .otherwise(1.0)
        )
    else:
        raise ValueError("Enabled flow calibration requires segments or factor")
    result = df.with_columns(
        qtrue.alias("q_corrected"),
        qtrue.alias("flow_lpm_q_corrected"),
        fq.alias("fq"),
    )
    for name in list(result.columns):
        if name.startswith(("sigma_0_", "sigma_b1999_nsc_")) and not name.endswith("_q_corrected"):
            result = result.with_columns((pl.col(name) * pl.col("fq")).alias(f"{name}_q_corrected"))
    return result


def process_l1_to_l1_5(df_l1: pl.DataFrame, absorption_config=None,
                       flow_config: FlowCalibrationConfig | None = None, output_path=None,
                       resolution: str = "1h", spot_area_mm2: float | None = None) -> pl.DataFrame:
    """Run L1-to-L1.5 absorption inversion and flow calibration.

    Delegates to :func:`psapkit.absorption.process_l1_to_l1_5`.

    Parameters
    ----------
    df_l1 : polars.DataFrame
        1-minute PSAP L1 telemetry DataFrame.
    absorption_config : AbsorptionConfig or None, optional
        Optical spot area and loading-correction parameters.
    flow_config : FlowCalibrationConfig or None, optional
        Sample flow calibration configuration; defaults to disabled when ``None``.
    output_path : str, pathlib.Path, or None, optional
        Optional ``.parquet`` or ``.csv`` output file path.
    resolution : {'1h', '1m'}, optional
        Output averaging interval (default ``'1h'``).
    spot_area_mm2 : float or None, optional
        Override filter spot area in mm^2.

    Returns
    -------
    polars.DataFrame
        Processed L1.5 DataFrame at the requested time resolution.
    """
    from .absorption import process_l1_to_l1_5 as _process_l1_to_l1_5
    return _process_l1_to_l1_5(
        df_l1,
        absorption_config=absorption_config,
        flow_config=flow_config,
        output_path=output_path,
        resolution=resolution,
        spot_area_mm2=spot_area_mm2,
    )
