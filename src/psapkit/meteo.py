"""Meteorological wind-vector decomposition and hourly aggregation.

Converts meteorological wind speed (m/s) and direction (degrees clockwise
from true north, indicating wind origin) into zonal/meridional vector
components, aggregates left-labeled hourly averages, and evaluates sub-hourly
wind-direction contamination against static or epoch-specific station sectors.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math

import polars as pl


def _align_cutoff_dt(dt: datetime, ts_dtype: pl.DataType) -> datetime:
    if isinstance(ts_dtype, pl.Datetime) and ts_dtype.time_zone is not None:
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
    return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt


def _single_sector_expr(wd_norm: pl.Expr, valid_wd: pl.Expr, sector: tuple[float, float]) -> pl.Expr:
    span = float(sector[1]) - float(sector[0])
    if span >= 360.0:
        return valid_wd
    lo = float(sector[0]) % 360.0
    hi = float(sector[1]) % 360.0
    # Wrap-around sectors (lo > hi, e.g. 340-20 deg) require OR instead of AND.
    in_sec = (wd_norm >= lo) & (wd_norm <= hi) if lo <= hi else (wd_norm >= lo) | (wd_norm <= hi)
    return (valid_wd & in_sec).fill_null(False)


def _wd_in_sector_expr(
    wd_col: str,
    timestamp_col: str,
    ts_dtype: pl.DataType,
    wd_contam_sector: tuple[float, float] = (20.0, 110.0),
    wd_contam_sectors: tuple[tuple[datetime | None, tuple[float, float]], ...] | None = None,
) -> pl.Expr:
    """Build a Polars boolean expression testing wind direction against static or epoch sectors."""
    wd_raw = pl.col(wd_col).cast(pl.Float64)
    valid_wd = wd_raw.is_not_null() & wd_raw.is_finite()
    wd_norm = ((wd_raw % 360.0) + 360.0) % 360.0

    if not wd_contam_sectors:
        return _single_sector_expr(wd_norm, valid_wd, wd_contam_sector)

    base_sector = wd_contam_sector
    dated_rules: list[tuple[datetime, tuple[float, float]]] = []
    for start_dt, sec in wd_contam_sectors:
        if start_dt is None:
            base_sector = sec
        else:
            dated_rules.append((_align_cutoff_dt(start_dt, ts_dtype), sec))

    dated_rules.sort(key=lambda item: item[0], reverse=True)
    if not dated_rules:
        return _single_sector_expr(wd_norm, valid_wd, base_sector)

    ts = pl.col(timestamp_col)
    chain: pl.When | None = None
    for cutoff, sec in dated_rules:
        cond = ts >= pl.lit(cutoff).cast(ts_dtype)
        branch = _single_sector_expr(wd_norm, valid_wd, sec)
        chain = pl.when(cond).then(branch) if chain is None else chain.when(cond).then(branch)
    return chain.otherwise(_single_sector_expr(wd_norm, valid_wd, base_sector)).fill_null(False)


def compute_uv_wind(df: pl.DataFrame, speed_col: str = "wind_speed", direction_col: str = "wind_direction") -> pl.DataFrame:
    """Compute eastward (``u_wind``) and northward (``v_wind``) wind components.

    Follows the meteorological convention where direction denotes where the
    wind blows *from* (0 deg = north, 90 deg = east), so ``u = -ws * sin(dir)``
    and ``v = -ws * cos(dir)`` in m/s.

    Parameters
    ----------
    df : polars.DataFrame
        Input DataFrame containing wind speed (m/s) and meteorological direction
        (deg) columns.
    speed_col : str, optional
        Column name holding scalar wind speed in m/s.
    direction_col : str, optional
        Column name holding meteorological wind direction in degrees.

    Returns
    -------
    polars.DataFrame
        Input DataFrame with added ``u_wind`` and ``v_wind`` (m/s) columns.
    """
    if speed_col not in df.columns or direction_col not in df.columns:
        raise ValueError("wind speed and direction columns are required")
    direction = pl.col(direction_col).cast(pl.Float64) * (math.pi / 180.0)
    return df.with_columns((-pl.col(speed_col) * direction.sin()).alias("u_wind"), (-pl.col(speed_col) * direction.cos()).alias("v_wind"))


def aggregate_meteo_hourly(
    df: pl.DataFrame,
    timestamp_col: str = "timestamp",
    wd_contam_sector: tuple[float, float] | None = None,
    wd_contam_sectors: tuple[tuple[datetime | None, tuple[float, float]], ...] | None = None,
) -> pl.DataFrame:
    """Aggregate meteorological observations into left-labeled hourly averages.

    When ``u_wind`` and ``v_wind`` are present, reconstructs hourly vector-mean
    wind speed (m/s) and direction (deg). If a contamination sector or epoch
    schedule is provided, evaluates sub-hourly observations to compute
    ``has_wd_contam_1m`` (true if any observation in the hour lies within the
    contaminated sector).

    Parameters
    ----------
    df : polars.DataFrame
        Sub-hourly or hourly meteorology DataFrame indexed by ``timestamp_col``.
    timestamp_col : str, optional
        Timestamp column name used for dynamic hourly grouping.
    wd_contam_sector : tuple of (float, float) or None, optional
        Static contaminated wind-direction range ``(min_deg, max_deg)`` in
        degrees (0-360).
    wd_contam_sectors : tuple of (datetime or None, tuple of (float, float)) or None, optional
        Time-ordered ``(start_time, (min_deg, max_deg))`` epoch rules for
        piecewise wind-sector contamination screening.

    Returns
    -------
    polars.DataFrame
        Hourly aggregated meteorology DataFrame with vector-averaged wind fields
        (when ``u_wind``/``v_wind`` exist) and optional ``has_wd_contam_1m``.
    """
    values = [c for c, dtype in zip(df.columns, df.dtypes) if c != timestamp_col and dtype.is_numeric()]
    if not values:
        raise ValueError("No numeric meteorological columns to aggregate")

    aggs: list[pl.Expr] = [pl.col(c).mean() for c in values]
    work = df.sort(timestamp_col)
    compute_1m_flag = (wd_contam_sector is not None) or (wd_contam_sectors is not None)
    if compute_1m_flag:
        wd_col = next((c for c in ("wind_direction", "wd", "wd_vec") if c in df.columns), None)
        if wd_col is not None:
            flag_expr = _wd_in_sector_expr(
                wd_col,
                timestamp_col,
                df.schema[timestamp_col],
                wd_contam_sector or (20.0, 110.0),
                wd_contam_sectors,
            ).alias("_wd_contam_1m")
            work = work.with_columns(flag_expr)
            aggs.append(pl.col("_wd_contam_1m").any().fill_null(False).alias("has_wd_contam_1m"))
        else:
            aggs.append(pl.lit(False).alias("has_wd_contam_1m"))

    result = work.group_by_dynamic(timestamp_col, every="1h", closed="left").agg(aggs)
    if "u_wind" in result.columns and "v_wind" in result.columns:
        result = result.with_columns(
            (pl.col("u_wind").pow(2) + pl.col("v_wind").pow(2)).sqrt().alias("wind_speed"),
            ((pl.arctan2(-pl.col("u_wind"), -pl.col("v_wind"))) * (180.0 / math.pi) % 360.0).alias("wind_direction"),
        )
    return result
