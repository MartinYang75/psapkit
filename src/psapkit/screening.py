"""Non-destructive L1.5-to-L2 quality-control screening and transient detection.

Evaluates sample flow (< 0.5 L/min), filter transmittance (< 0.70), 10-min
spikes, static or epoch-specific station wind-sector contamination, calm winds
(< 2.0 m/s), separate PSAP/nephelometer maintenance blacklists, and decoupled
multi-scale Hampel + Isolation Forest transient plumes on PSAP green
absorption (``sigma_b1999_nsc_green``). Also packs all 18 canonical QC bits into
a 5-digit uppercase hexadecimal string (``qc_flags_hex``).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

from .meteo import _align_cutoff_dt, _wd_in_sector_expr
from .pipeline import _save

CANONICAL_FLAG_BITS: tuple[str, ...] = (
    "flag_has_psap",
    "flag_has_nephe",
    "flag_has_meteo",
    "flag_low_flow",
    "flag_tr_low",
    "flag_spike_10m",
    "flag_wd_contam_1m",
    "flag_wd_contam_1h",
    "flag_ws_low",
    "flag_wind_contam",
    "flag_psap_blacklist",
    "flag_nephe_blacklist",
    "flag_rapid_transient",
    "flag_bsc_gt_sca",
    "flag_rayleigh_leak",
    "flag_had_zero_check",
    "flag_had_span_check",
    "flag_clean_joint",
)

PSAP_SCREENING_SIGNAL_CANDIDATES: tuple[str, ...] = (
    "sigma_b1999_nsc_green",
    "sigma_b1999_green_q_corrected",  # legacy pre-v0.2.0 nsc alias only
    "sigma_0_green_q_corrected",
    "sigma_0_q_corrected_green",
    "sigma_0_green",
)

_NEPHE_CONTEXT_COLS: frozenset[str] = frozenset({
    "sca_450", "sca_525", "sca_635",
    "SCA450_L2", "SCA525_L2", "SCA635_L2",
    "bsc_450", "bsc_525", "bsc_635",
    "BSC450_L2", "BSC525_L2", "BSC635_L2",
    "n_zero_rows", "n_span_rows",
    "flag_bsc_gt_sca", "is_rayleigh_leak_suspect", "flag_rayleigh_leak",
    "flag_had_zero_check", "flag_had_span_check",
})

_NEPHE_FLAG_COLS: frozenset[str] = frozenset({
    "flag_has_nephe",
    "flag_nephe_blacklist",
    "flag_bsc_gt_sca",
    "flag_rayleigh_leak",
    "flag_had_zero_check",
    "flag_had_span_check",
    "flag_clean_nephe",
    "flag_clean_joint",
})

CANONICAL_L2_COLUMN_ORDER: tuple[str, ...] = (
    "timestamp",
    "spot_id",
    "flow_lpm_q_corrected",
    "tr_recomputed_blue", "tr_recomputed_green", "tr_recomputed_red",
    "sigma_0_blue", "sigma_0_green", "sigma_0_red",
    "sigma_0_blue_q_corrected", "sigma_0_green_q_corrected", "sigma_0_red_q_corrected",
    "sigma_0_q_corrected_blue", "sigma_0_q_corrected_green", "sigma_0_q_corrected_red",
    "sigma_b1999_nsc_blue", "sigma_b1999_nsc_green", "sigma_b1999_nsc_red",
    "sigma_b1999_blue_q_corrected", "sigma_b1999_green_q_corrected", "sigma_b1999_red_q_corrected",
    "sigma_b1999_blue", "sigma_b1999_green", "sigma_b1999_red",
    "sigma_v2010_blue", "sigma_v2010_green", "sigma_v2010_red",
    "sca_450", "sca_525", "sca_635",
    "bsc_450", "bsc_525", "bsc_635",
    "sca_467_interp", "sca_530_interp", "sca_660_interp",
    "ssa_b1999_blue", "ssa_b1999_green", "ssa_b1999_red",
    "ssa_v2010_blue", "ssa_v2010_green", "ssa_v2010_red",
    "sae_450_635",
    "aae_b1999_nsc_467_660", "aae_b1999_467_660", "aae_v2010_467_660",
    "ws", "wd", "temp", "pressure", "aurora_rh",
    "flag_has_psap", "flag_has_nephe", "flag_has_meteo",
    "flag_low_flow", "flag_tr_low", "flag_spike_10m",
    "flag_wd_contam_1m", "flag_wd_contam_1h", "flag_wd_contam",
    "flag_ws_low", "flag_wind_contam",
    "flag_psap_blacklist", "flag_nephe_blacklist",
    "flag_rapid_transient", "flag_bsc_gt_sca", "flag_rayleigh_leak",
    "flag_had_zero_check", "flag_had_span_check",
    "flag_clean_psap", "flag_clean_nephe", "flag_clean_joint",
    "qc_flags_hex",
)

TRANSIENT_DIAGNOSTIC_COLS: tuple[str, ...] = (
    "med_13h",
    "med_73h",
    "med_361h",
    "hampel_z_local",
    "hampel_z_synoptic",
    "hampel_z_361h",
    "turnaround_z",
    "oscillation_z",
    "iforest_prob",
)


@dataclass(frozen=True)
class ScreeningConfig:
    """Configuration for PSAP and Aurora 3000 L2 QA/QC screening rules.

    Controls physical thresholds (flow rate, transmittance, wind speed, and
    wind-direction contamination sectors), manual blacklist sources,
    multi-scale Hampel / Isolation Forest transient-screening parameters,
    hexadecimal flag packing, and canonical output column pruning.

    Attributes
    ----------
    min_flow_lpm : float, optional
        Minimum valid PSAP flow rate (L/min); lower or null values raise
        ``flag_low_flow``.
    tr_low_threshold : float, optional
        Minimum valid transmittance cutoff raising ``flag_tr_low`` when any
        band drops below ``tr_low_threshold`` (excluded from ``flag_clean_psap``
        when ``enable_tr_screening`` is ``True``).
    enable_tr_screening : bool, optional
        Whether to exclude ``flag_tr_low`` (``Tr < 0.70``) hours from
        ``flag_clean_psap`` (defaults to ``True``, aligned with WMO/GAW Report
        No. 227 and Virkkula et al., 2022 Sect. 2.4).
    wd_contam_sector : tuple of (float, float), optional
        Default station contamination wind-direction sector ``(min_deg, max_deg)``
        in degrees (0-360).
    min_wind_speed : float, optional
        Minimum hourly vector wind speed (m/s) before ``flag_ws_low`` triggers.
    enable_transient_screening : bool, optional
        Whether to execute :func:`detect_rapid_transients`.
    wd_contam_sectors : tuple or None, optional
        Optional dated ``(start_time, (min_deg, max_deg))`` epoch schedule.
    wd_contam_mode : {'1m', '1h'}, optional
        Active wind-direction flag used in ``flag_wind_contam``.
    psap_blacklist : str, pathlib.Path, polars.DataFrame, or None, optional
        Half-open ``[start_time, end_time)`` PSAP fault/maintenance intervals.
    nephe_blacklist : str, pathlib.Path, polars.DataFrame, or None, optional
        Half-open ``[start_time, end_time)`` nephelometer fault intervals.
    pack_flags_hex : bool, optional
        Whether to emit 5-digit hex bitmask column ``qc_flags_hex``.
    compact_output : bool, optional
        Prune internal screening intermediates and omit nephelometer/joint
        columns when no nephelometer context is present.
    """

    min_flow_lpm: float = 0.5
    tr_low_threshold: float = 0.70
    wd_contam_sector: tuple[float, float] = (20.0, 110.0)
    min_wind_speed: float = 2.0
    manual_blacklist: str | Path | pl.DataFrame | None = None
    enable_transient_screening: bool = True
    hampel_windows: tuple[int, ...] = (13, 73, 361)
    hampel_min_samples: tuple[int, ...] = (3, 12, 36)
    hampel_sigma: float = 3.0
    local_hampel_threshold: float = 3.5
    local_turnaround_threshold: float = 2.0
    local_iforest_threshold: float = 0.65
    extreme_local_threshold: float = 4.5
    synoptic_threshold: float = 6.0
    synoptic_local_threshold: float = 2.5
    oscillation_threshold: float = 3.5
    oscillation_synoptic_threshold: float = 1.8
    noise_floor: float = 0.002
    monthly_mad_cap_factor: float = 1.2
    monthly_sparse_count: int = 120
    synoptic_min_count: int = 36
    monthly_mad_min_count: int = 36
    iforest_estimators: int = 200
    iforest_contamination: float = 0.04
    iforest_random_state: int = 42
    iforest_n_jobs: int = -1
    iforest_min_samples: int = 8
    iforest_score_threshold: float = 0.65
    gap_window: int = 6
    gap_min_contaminated: int = 4
    gap_proximity_window: int = 19
    plume_seed_z: float = 3.5
    plume_seed_absorption: float = 0.032
    plume_primary_z: float = 2.8
    plume_synoptic_threshold: float = 2.2
    plume_long_threshold: float = 2.5
    plume_max_gap: int = 3
    enable_flow_screening: bool = True
    enable_tr_screening: bool = True
    enable_wind_screening: bool = True
    wd_contam_sectors: tuple[tuple[datetime | None, tuple[float, float]], ...] | None = None
    wd_contam_mode: Literal["1m", "1h"] = "1m"
    psap_blacklist: str | Path | pl.DataFrame | None = None
    nephe_blacklist: str | Path | pl.DataFrame | None = None
    include_transient_diagnostics: bool = False
    include_meteo_cols: bool = True
    pack_flags_hex: bool = False
    drop_packed_flags: bool = False
    compact_output: bool = True

    def __post_init__(self):
        if len(self.hampel_windows) != 3 or len(self.hampel_min_samples) != 3:
            raise ValueError("hampel_windows and hampel_min_samples must have three entries")
        if any(w < 1 for w in self.hampel_windows) or any(m < 1 for m in self.hampel_min_samples):
            raise ValueError("Hampel windows and minimum sample counts must be positive")
        if not 0 < self.iforest_contamination <= 0.5:
            raise ValueError("iforest_contamination must be in (0, 0.5]")
        if self.wd_contam_mode not in {"1m", "1h"}:
            raise ValueError("wd_contam_mode must be '1m' or '1h'")

    @classmethod
    def dome_c_default(cls, post2014_sector: tuple[float, float] = (20.0, 120.0)) -> "ScreeningConfig":
        """Return the Dome C multi-epoch wind-sector screening preset.

        Applies ``(20.0, 110.0)`` deg prior to 2014-01-01 and ``post2014_sector``
        thereafter.

        Parameters
        ----------
        post2014_sector : tuple of (float, float), optional
            Contaminated wind-direction bounds (deg) applied from 2014-01-01
            onward.

        Returns
        -------
        ScreeningConfig
            Configured Dome C screening preset.
        """
        return cls(
            wd_contam_sector=(20.0, 110.0),
            wd_contam_sectors=(
                (None, (20.0, 110.0)),
                (datetime(2014, 1, 1), post2014_sector),
            ),
        )


def encode_flags_hex(
    df: pl.DataFrame,
    flag_cols: tuple[str, ...] = CANONICAL_FLAG_BITS,
    out_col: str = "qc_flags_hex",
    drop_bool_cols: bool = False,
) -> pl.DataFrame:
    """Pack boolean QC flag columns into a hexadecimal bitmask column.

    Encodes each column in ``flag_cols`` as bit ``k`` (``1 << k``) into a
    zero-padded uppercase hexadecimal string (width >= 4 hex digits; 5 digits
    for the 18 canonical flags in :data:`CANONICAL_FLAG_BITS`). Columns absent
    from ``df`` and ``null`` entries are explicitly encoded as ``False`` (0).

    Parameters
    ----------
    df : polars.DataFrame
        Input L2 DataFrame containing boolean QC flag columns.
    flag_cols : tuple of str, optional
        Ordered unique bit definitions matching bit positions ``0..len-1``.
    out_col : str, optional
        Output column name for the hexadecimal bitmask string.
    drop_bool_cols : bool, optional
        Drop individual boolean columns listed in ``flag_cols`` after encoding.

    Returns
    -------
    polars.DataFrame
        DataFrame with the added ``out_col`` hexadecimal column.
    """
    if len(flag_cols) > 64:
        raise ValueError("encode_flags_hex supports at most 64 flag columns")
    if len(set(flag_cols)) != len(flag_cols):
        raise ValueError("flag_cols must not contain duplicate flag names")
    width = max(4, (len(flag_cols) + 3) // 4)
    masks = np.zeros(df.height, dtype=np.uint64)
    # Accumulate bit k as (1 << k) in uint64; absent cols & nulls remain 0 (False).
    for bit_idx, col_name in enumerate(flag_cols):
        if col_name in df.columns:
            arr = df[col_name].cast(pl.Boolean).fill_null(False).to_numpy().astype(np.uint64)
            masks |= arr << np.uint64(bit_idx)
    hex_series = pl.Series(out_col, [f"{int(val):0{width}X}" for val in masks], dtype=pl.String)
    out = df.with_columns(hex_series)
    if drop_bool_cols:
        to_drop = [c for c in flag_cols if c in out.columns]
        if to_drop:
            out = out.drop(to_drop)
    return out


def decode_flags_hex(
    hex_series_or_df: pl.DataFrame | pl.Series,
    flag_cols: tuple[str, ...] = CANONICAL_FLAG_BITS,
    col: str = "qc_flags_hex",
) -> pl.DataFrame:
    """Unpack a hexadecimal QC bitmask back into individual boolean columns.

    Parameters
    ----------
    hex_series_or_df : polars.DataFrame or polars.Series
        Either a DataFrame holding ``col`` or a standalone hexadecimal Series.
    flag_cols : tuple of str, optional
        Ordered unique flag names matching bit positions ``0..len-1``.
    col : str, optional
        Column name to decode when ``hex_series_or_df`` is a DataFrame.

    Returns
    -------
    polars.DataFrame
        DataFrame containing the unpacked boolean QC columns (or augmented input
        DataFrame when a DataFrame was supplied).
    """
    if len(flag_cols) > 64:
        raise ValueError("decode_flags_hex supports at most 64 flag columns")
    if len(set(flag_cols)) != len(flag_cols):
        raise ValueError("flag_cols must not contain duplicate flag names")
    if isinstance(hex_series_or_df, pl.DataFrame):
        if col not in hex_series_or_df.columns:
            raise ValueError(f"Column {col!r} not found in DataFrame")
        series = hex_series_or_df[col]
        base_df: pl.DataFrame | None = hex_series_or_df
    else:
        series = hex_series_or_df
        base_df = None

    parsed = [int(str(v).strip(), 16) if v is not None else None for v in series.to_list()]
    decoded = [
        pl.Series(name, [None if val is None else bool((val >> i) & 1) for val in parsed], dtype=pl.Boolean)
        for i, name in enumerate(flag_cols)
    ]
    return base_df.with_columns(decoded) if base_df is not None else pl.DataFrame(decoded)


def _rolling_exprs(config: ScreeningConfig) -> list[pl.Expr]:
    (w13, w73, w361), (n13, n73, n361) = config.hampel_windows, config.hampel_min_samples
    base = pl.col("s_base")
    med13 = base.rolling_median(window_size=w13, min_samples=n13, center=True)
    med73 = base.rolling_median(window_size=w73, min_samples=n73, center=True)
    med361 = base.rolling_median(window_size=w361, min_samples=n361, center=True)
    mad13 = (base - med13).abs().rolling_median(window_size=w13, min_samples=n13, center=True)
    mad73 = (base - med73).abs().rolling_median(window_size=w73, min_samples=n73, center=True)
    mad361 = (base - med361).abs().rolling_median(window_size=w361, min_samples=n361, center=True)
    return [
        med13.alias("med_13h"), mad13.alias("mad_13h"),
        med73.alias("_med_73h_raw"), mad73.alias("_mad_73h_raw"),
        med361.alias("med_361h"), mad361.alias("mad_361h"),
        base.is_not_null().cast(pl.Int32).rolling_sum(window_size=w73, min_samples=1, center=True).alias("n_valid_73h"),
        base.is_not_null().cast(pl.Int32).rolling_sum(window_size=w361, min_samples=1, center=True).alias("n_valid_361h"),
    ]


def detect_rapid_transients(
    df: pl.DataFrame,
    config: ScreeningConfig | None = None,
    signal_col: str | None = None,
    candidate_col: str = "flag_base_candidate",
    include_diagnostics: bool | None = None,
) -> pl.DataFrame:
    """Detect rapid local pollution spikes and plumes in PSAP green absorption.

    Evaluates multi-scale Hampel z-scores (13 h local, 73 h synoptic, 361 h
    background) on a continuous hourly grid, trains an Isolation Forest
    outlier model on five temporal shape features across pre-screened clean
    candidates, and applies bidirectional plume propagation near wind/flow
    contamination clusters (``near_contam_24h``).

    Parameters
    ----------
    df : polars.DataFrame
        PSAP hourly or sub-hourly DataFrame with ``timestamp`` and a PSAP-only
        green absorption signal (Mm^-1).
    config : ScreeningConfig or None, optional
        Hampel window, Isolation Forest, and plume propagation thresholds.
    signal_col : str or None, optional
        Explicit absorption column name (Mm^-1); defaults to first match in
        :data:`PSAP_SCREENING_SIGNAL_CANDIDATES`.
    candidate_col : str, optional
        Boolean mask column identifying pre-screened background candidates.
    include_diagnostics : bool or None, optional
        Whether to append intermediate diagnostic columns (rolling medians,
        z-scores, and ``iforest_prob``) to the output.

    Returns
    -------
    polars.DataFrame
        Input DataFrame with ``flag_rapid_transient`` and optional diagnostics.
    """
    cfg = config or ScreeningConfig()
    inc_diag = cfg.include_transient_diagnostics if include_diagnostics is None else bool(include_diagnostics)
    if df.is_empty():
        empty_cols = [pl.Series("flag_rapid_transient", [], dtype=pl.Boolean)]
        if inc_diag:
            empty_cols = [pl.Series(c, [], dtype=pl.Float64) for c in TRANSIENT_DIAGNOSTIC_COLS] + empty_cols
        return df.with_columns(empty_cols)
    if "timestamp" not in df.columns:
        raise ValueError("Transient screening requires timestamp")
    signal = signal_col or next((c for c in PSAP_SCREENING_SIGNAL_CANDIDATES if c in df.columns), None)
    if signal is None:
        raise ValueError("Transient screening requires a green absorption signal")
    if candidate_col not in df.columns:
        source_expr = pl.col(signal).is_not_null().is_finite()
        df = df.with_columns(source_expr.alias(candidate_col))

    source = df.select("timestamp", pl.col(signal).cast(pl.Float64).alias("_signal"), pl.col(candidate_col).fill_null(False).alias("_candidate"))
    source = source.group_by("timestamp").agg(pl.col("_signal").mean(), pl.col("_candidate").any()).sort("timestamp")
    start = source["timestamp"].min().replace(minute=0, second=0, microsecond=0)
    end = source["timestamp"].max().replace(minute=0, second=0, microsecond=0)
    # Continuous 1-h grid ensures rolling windows span elapsed hours across gaps.
    grid = pl.DataFrame({"timestamp": pl.datetime_range(start, end, interval="1h", eager=True)})
    grid = grid.join(source, on="timestamp", how="left").sort("timestamp").with_columns(
        pl.when(pl.col("_candidate").fill_null(False)).then(pl.col("_signal")).otherwise(None).alias("s_base")
    ).with_columns(_rolling_exprs(cfg))

    grid = grid.with_columns(pl.col("timestamp").dt.month().alias("_month"))
    monthly = grid.filter(pl.col("_candidate").fill_null(False)).group_by("_month").agg([
        pl.col("_signal").median().alias("_mon_med"),
        (pl.col("_signal") - pl.col("_signal").median()).abs().median().alias("_mon_mad"),
        pl.col("_signal").count().alias("_mon_n"),
    ])
    grid = grid.join(monthly, on="_month", how="left").with_columns([
        pl.coalesce("med_361h", "_mon_med").alias("med_361h"),
        pl.coalesce("mad_361h", "_mon_mad").alias("mad_361h"),
    ]).with_columns(
        pl.when(pl.col("n_valid_361h") < cfg.monthly_sparse_count)
        .then(pl.min_horizontal(pl.col("mad_361h"), cfg.monthly_mad_cap_factor * pl.col("_mon_mad")))
        .otherwise(pl.col("mad_361h")).alias("mad_361h")
    ).with_columns([
        pl.when(pl.col("n_valid_73h") >= cfg.synoptic_min_count)
        .then(pl.min_horizontal(pl.col("_med_73h_raw"), pl.col("med_361h") * 1.5))
        .otherwise(pl.col("med_361h")).alias("med_73h"),
        pl.when(pl.col("n_valid_73h") >= cfg.synoptic_min_count)
        .then(pl.col("_mad_73h_raw")).otherwise(pl.col("mad_361h")).alias("mad_73h"),
    ]).with_columns([
        pl.coalesce("med_73h", "_mon_med").alias("med_73h"),
        pl.coalesce("mad_73h", "_mon_mad").alias("mad_73h"),
        # Normal-consistent MAD scale (1.4826 * MAD) floored at instrumental noise.
        pl.max_horizontal(1.4826 * pl.min_horizontal(pl.col("mad_13h"), pl.col("mad_73h")), cfg.noise_floor).alias("scale_local"),
        pl.max_horizontal(1.4826 * pl.col("mad_73h"), cfg.noise_floor).alias("scale_synoptic"),
        pl.max_horizontal(1.4826 * pl.col("mad_361h"), cfg.noise_floor).alias("scale_361h"),
    ])

    base = pl.col("s_base")
    prev = base.shift(1).fill_null(base.shift(2)).fill_null(base.shift(3))
    nxt = base.shift(-1).fill_null(base.shift(-2)).fill_null(base.shift(-3))
    grid = grid.with_columns([
        ((base - pl.col("med_13h")) / pl.col("scale_local")).alias("hampel_z_local"),
        ((base - pl.col("med_73h")) / pl.col("scale_synoptic")).alias("hampel_z_synoptic"),
        ((base - pl.col("med_361h")) / pl.col("scale_361h")).alias("hampel_z_361h"),
        ((base - 0.5 * (prev + nxt)) / pl.col("scale_local")).alias("turnaround_z"),
        pl.max_horizontal((base - prev).abs() / pl.col("scale_synoptic"), (base - nxt).abs() / pl.col("scale_synoptic")).alias("oscillation_z"),
    ])
    # Mark hours adjacent to wind/flow/blacklist clusters (null PSAP gaps = 0).
    contaminated = (~pl.col("_candidate").fill_null(True)).cast(pl.Int32)
    grid = grid.with_columns((contaminated.rolling_sum(window_size=cfg.gap_window, min_samples=1, center=True) >= cfg.gap_min_contaminated).alias("_gap_seed"))
    grid = grid.with_columns(pl.col("_gap_seed").cast(pl.Int32).rolling_max(window_size=cfg.gap_proximity_window, min_samples=1, center=True).cast(pl.Boolean).alias("near_contam_24h"))

    feature_cols = ["hampel_z_local", "hampel_z_synoptic", "step_prev_z", "step_next_z", "turnaround_z"]
    grid = grid.with_columns([
        ((base - prev).abs() / pl.col("scale_synoptic")).alias("step_prev_z"),
        ((base - nxt).abs() / pl.col("scale_synoptic")).alias("step_next_z"),
    ])
    candidate_rows = grid.filter(pl.col("_candidate").fill_null(False))
    grid = grid.with_columns(pl.lit(None, dtype=pl.Float64).alias("iforest_prob"))
    if candidate_rows.height >= max(2, cfg.iforest_min_samples):
        train = candidate_rows.select(feature_cols).fill_nan(0).fill_null(0).to_numpy()
        fit = IsolationForest(n_estimators=cfg.iforest_estimators, contamination=cfg.iforest_contamination,
                              random_state=cfg.iforest_random_state, n_jobs=cfg.iforest_n_jobs)
        fit.fit(train)
        valid = grid.filter(pl.col("hampel_z_local").is_not_null())
        all_features = valid.select(feature_cols).fill_nan(0).fill_null(0).to_numpy()
        scores = fit.decision_function(all_features)
        # Invert and min-max normalize IF decision score so higher => more anomalous.
        low, high = float(scores.min()), float(scores.max())
        probability = (high - scores) / (high - low) if high > low else np.zeros_like(scores)
        probability = np.clip(probability, 0.0, 1.0)
        prob_values = np.full(grid.height, np.nan)
        positions = grid.with_row_index("_row").filter(pl.col("hampel_z_local").is_not_null())["_row"].to_numpy()
        prob_values[positions] = probability
        grid = grid.with_columns(pl.Series("iforest_prob", prob_values, dtype=pl.Float64))

    cond1 = (pl.col("hampel_z_local") > cfg.local_hampel_threshold) & ((pl.col("turnaround_z") > cfg.local_turnaround_threshold) | (pl.col("iforest_prob") > cfg.local_iforest_threshold))
    cond2 = (pl.col("hampel_z_local") > cfg.extreme_local_threshold) | ((pl.col("hampel_z_synoptic") > cfg.synoptic_threshold) & (pl.col("hampel_z_local") > cfg.synoptic_local_threshold))
    cond3 = (pl.col("oscillation_z") > cfg.oscillation_threshold) & (pl.col("hampel_z_synoptic") > cfg.oscillation_synoptic_threshold)
    candidate = pl.col("_candidate").fill_null(False)
    primary = ((cond1 | cond2 | cond3) & candidate).fill_null(False)
    seed = (pl.col("near_contam_24h") & (pl.col("hampel_z_361h") > cfg.plume_seed_z) & (base > cfg.plume_seed_absorption) & candidate).fill_null(False)
    grid = grid.with_columns([primary.alias("_primary"), seed.alias("_seed")])

    primary_np = grid["_primary"].to_numpy().astype(bool)
    seed_np = (grid["_seed"] | (grid["_primary"] & grid["near_contam_24h"] & (grid["hampel_z_361h"] > cfg.plume_primary_z))).to_numpy().astype(bool)
    hz_syn = np.nan_to_num(grid["hampel_z_synoptic"].to_numpy(), nan=0.0)
    hz_long = np.nan_to_num(grid["hampel_z_361h"].to_numpy(), nan=0.0)
    candidate_np = grid["_candidate"].fill_null(False).to_numpy().astype(bool)
    propagated = primary_np | seed_np
    for direction in (1, -1):
        active = False
        gap = 0
        indices = range(grid.height) if direction == 1 else range(grid.height - 1, -1, -1)
        for i in indices:
            if seed_np[i]:
                active, gap = True, 0
            if not active:
                continue
            if candidate_np[i]:
                if hz_syn[i] > cfg.plume_synoptic_threshold or hz_long[i] > cfg.plume_long_threshold:
                    propagated[i], gap = True, 0
                else:
                    active, gap = False, 0
            else:
                gap += 1
                if gap > cfg.plume_max_gap:
                    active, gap = False, 0

    select_cols = ["timestamp", *TRANSIENT_DIAGNOSTIC_COLS] if inc_diag else ["timestamp"]
    diag = grid.select(select_cols).with_columns(pl.Series("flag_rapid_transient", propagated))
    return df.join(diag, on="timestamp", how="left").with_columns(pl.col("flag_rapid_transient").fill_null(False)).sort("timestamp")


def _load_blacklist(source: str | Path | pl.DataFrame) -> pl.DataFrame:
    bl = source if isinstance(source, pl.DataFrame) else pl.read_csv(source, try_parse_dates=True)
    if not {"start_time", "end_time"}.issubset(bl.columns):
        raise ValueError("Blacklist requires start_time and end_time columns")
    for col in ("start_time", "end_time"):
        if bl.schema[col] == pl.String:
            bl = bl.with_columns(pl.col(col).str.to_datetime())
    return bl


def _is_calibration_mask(df: pl.DataFrame) -> list[bool]:
    if "major_state" in df.columns:
        return (df["major_state"].cast(pl.String).fill_null("00") != "00").to_list()
    if "is_calibration" in df.columns:
        return df["is_calibration"].cast(pl.Boolean).fill_null(False).to_list()
    return [False] * df.height


def _eval_blacklist(
    df: pl.DataFrame,
    sources: tuple[str | Path | pl.DataFrame | None, ...],
    out_col: str,
) -> pl.Series:
    active_sources = [s for s in sources if s is not None]
    if not active_sources or df.is_empty():
        return pl.Series(out_col, [False] * df.height, dtype=pl.Boolean)

    times = df["timestamp"].to_list()
    ts_dtype = df.schema["timestamp"]
    is_hourly = df.height >= 2 and (df["timestamp"].diff().drop_nulls().median().total_seconds() >= 3300.0)
    is_cal = _is_calibration_mask(df)
    flags = [False] * df.height

    for src in active_sources:
        bl = _load_blacklist(src)
        if bl.is_empty():
            continue
        starts = [_align_cutoff_dt(dt, ts_dtype) for dt in bl["start_time"].to_list()]
        ends = [_align_cutoff_dt(dt, ts_dtype) for dt in bl["end_time"].to_list()]
        scopes = (
            [(s or "all_including_cal").strip().lower() for s in bl["scope"].cast(pl.String).to_list()]
            if "scope" in bl.columns
            else ["all_including_cal"] * bl.height
        )
        one_hour = timedelta(hours=1)
        for row_idx, ts in enumerate(times):
            if flags[row_idx]:
                continue
            for start, end, scope_val in zip(starts, ends, scopes):
                if is_hourly:
                    overlaps = (ts + one_hour > start) and (ts < end)
                else:
                    overlaps = (ts == start) if start == end else (ts >= start) and (ts < end)
                if not overlaps:
                    continue
                if scope_val == "ambient_only" and is_cal[row_idx]:
                    continue
                if scope_val in {"cal_only", "calibration_only"} and not is_cal[row_idx]:
                    continue
                flags[row_idx] = True
                break

    return pl.Series(out_col, flags, dtype=pl.Boolean)


def _has_nephe_context(df: pl.DataFrame, cfg: ScreeningConfig) -> bool:
    """Return True when nephelometer columns or blacklist are supplied."""
    return (cfg.nephe_blacklist is not None) or any(c in _NEPHE_CONTEXT_COLS for c in df.columns)


def _compute_24h_intensive_aops(df: pl.DataFrame, *, has_nephe_ctx: bool) -> pl.DataFrame:
    """Derive intensive AOPs from clean-pooled 24-h centered rolling means.

    Follows Virkkula et al. (2022, Sect. 2.4): averages are evaluated after
    finalizing ``flag_clean_psap``, ``flag_clean_nephe``, and ``flag_clean_joint``
    on a continuous 1-h calendar grid over ``[t - 12h, t + 11h]`` requiring at
    least 12 valid clean hours (retaining negative noise prior to averaging).
    Temporary 24-h extensive averages are discarded and never returned.
    """
    out = df.drop([c for c in ("sae_450_525", "sae_525_635") if c in df.columns])

    has_nsc_pair = {"sigma_b1999_nsc_blue", "sigma_b1999_nsc_red"}.issubset(out.columns)
    sca450_col = next((c for c in ("sca_450", "SCA450_L2") if c in out.columns), None) if has_nephe_ctx else None
    sca635_col = next((c for c in ("sca_635", "SCA635_L2") if c in out.columns), None) if has_nephe_ctx else None
    has_sae_pair = has_nephe_ctx and (sca450_col is not None) and (sca635_col is not None)

    bands_wl = (("blue", 467), ("green", 530), ("red", 660))
    if out.is_empty():
        empty_exprs: list[pl.Expr] = []
        if has_nsc_pair:
            empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias("aae_b1999_nsc_467_660"))
        if has_sae_pair:
            empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias("sae_450_635"))
        if has_nephe_ctx:
            for band, wl in bands_wl:
                sca_i = f"sca_{wl}_interp"
                if sca_i in out.columns and f"sigma_b1999_{band}" in out.columns:
                    empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias(f"ssa_b1999_{band}"))
                if sca_i in out.columns and f"sigma_v2010_{band}" in out.columns:
                    empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias(f"ssa_v2010_{band}"))
            if {"sigma_b1999_blue", "sigma_b1999_red"}.issubset(out.columns):
                empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias("aae_b1999_467_660"))
            if {"sigma_v2010_blue", "sigma_v2010_red"}.issubset(out.columns):
                empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias("aae_v2010_467_660"))
        return out.with_columns(empty_exprs) if empty_exprs else out

    def _masked_finite(col: str, mask_col: str) -> pl.Expr:
        v = pl.col(col).cast(pl.Float64).fill_nan(None)
        return pl.when(pl.col(mask_col).fill_null(False) & v.is_finite()).then(v).otherwise(None)

    pool_exprs: list[pl.Expr] = []
    if has_nsc_pair:
        pool_exprs.extend([
            _masked_finite("sigma_b1999_nsc_blue", "flag_clean_psap").alias("_24h_in_psap_nsc_blue"),
            _masked_finite("sigma_b1999_nsc_red", "flag_clean_psap").alias("_24h_in_psap_nsc_red"),
        ])
    if has_sae_pair:
        assert sca450_col is not None and sca635_col is not None
        pool_exprs.extend([
            _masked_finite(sca450_col, "flag_clean_nephe").alias("_24h_in_nephe_sca_450"),
            _masked_finite(sca635_col, "flag_clean_nephe").alias("_24h_in_nephe_sca_635"),
        ])
    if has_nephe_ctx:
        for band, wl in bands_wl:
            sca_i = f"sca_{wl}_interp"
            if sca_i in out.columns:
                pool_exprs.append(_masked_finite(sca_i, "flag_clean_joint").alias(f"_24h_in_joint_sca_{band}"))
            if f"sigma_b1999_{band}" in out.columns:
                pool_exprs.append(_masked_finite(f"sigma_b1999_{band}", "flag_clean_joint").alias(f"_24h_in_joint_b1999_{band}"))
            if f"sigma_v2010_{band}" in out.columns:
                pool_exprs.append(_masked_finite(f"sigma_v2010_{band}", "flag_clean_joint").alias(f"_24h_in_joint_v2010_{band}"))

    if not pool_exprs:
        return out

    temp_cols = [e.meta.output_name() for e in pool_exprs]
    work = out.with_columns([pl.col("timestamp").dt.truncate("1h").alias("_hr_ts"), *pool_exprs])
    hourly_src = (
        work.select(["_hr_ts", *temp_cols])
        .group_by("_hr_ts")
        .agg([pl.col(c).mean() for c in temp_cols])
        .sort("_hr_ts")
    )

    ts_dtype = out.schema["timestamp"]
    time_unit = ts_dtype.time_unit if isinstance(ts_dtype, pl.Datetime) else "us"
    time_zone = ts_dtype.time_zone if isinstance(ts_dtype, pl.Datetime) else None
    t_min = hourly_src["_hr_ts"].min()
    t_max = hourly_src["_hr_ts"].max()
    # Pad tail +11h so rolling_mean(24, min_samples=12).shift(-11) matches [t-12h, t+11h] at right edge.
    grid = pl.DataFrame({
        "_hr_ts": pl.datetime_range(
            t_min,
            t_max + timedelta(hours=11),
            interval="1h",
            time_unit=time_unit,
            time_zone=time_zone,
            eager=True,
        )
    })
    grid = grid.join(hourly_src, on="_hr_ts", how="left").sort("_hr_ts").with_columns([
        pl.col(c).rolling_mean(window_size=24, min_samples=12).shift(-11).alias(c)
        for c in temp_cols
    ])

    joined = work.select(["timestamp", "_hr_ts"] + [c for c in out.columns if c != "timestamp"]).join(
        grid, on="_hr_ts", how="left"
    )

    def _ang(ca: str, wla: float, cb: str, wlb: float, mask: str) -> pl.Expr:
        va, vb = pl.col(ca), pl.col(cb)
        ln_r = math.log(float(wla) / float(wlb))
        ok = pl.col(mask).fill_null(False) & va.is_finite() & vb.is_finite() & (va > 0.0) & (vb > 0.0)
        return pl.when(ok).then(-(va / vb).log() / ln_r).otherwise(None).cast(pl.Float64)

    def _ssa(cs: str, ca: str, mask: str) -> pl.Expr:
        vs, va = pl.col(cs), pl.col(ca)
        ok = pl.col(mask).fill_null(False) & vs.is_finite() & va.is_finite() & (vs > 0.0) & ((vs + va) > 0.0)
        return pl.when(ok).then(vs / (vs + va)).otherwise(None).cast(pl.Float64)

    aop_exprs: list[pl.Expr] = []
    if has_nsc_pair:
        aop_exprs.append(
            _ang("_24h_in_psap_nsc_blue", 467.0, "_24h_in_psap_nsc_red", 660.0, "flag_clean_psap").alias("aae_b1999_nsc_467_660")
        )
    if has_sae_pair:
        aop_exprs.append(
            _ang("_24h_in_nephe_sca_450", 450.0, "_24h_in_nephe_sca_635", 635.0, "flag_clean_nephe").alias("sae_450_635")
        )
    if has_nephe_ctx:
        for band, _wl in bands_wl:
            if f"_24h_in_joint_sca_{band}" in temp_cols and f"_24h_in_joint_b1999_{band}" in temp_cols:
                aop_exprs.append(
                    _ssa(f"_24h_in_joint_sca_{band}", f"_24h_in_joint_b1999_{band}", "flag_clean_joint").alias(f"ssa_b1999_{band}")
                )
            if f"_24h_in_joint_sca_{band}" in temp_cols and f"_24h_in_joint_v2010_{band}" in temp_cols:
                aop_exprs.append(
                    _ssa(f"_24h_in_joint_sca_{band}", f"_24h_in_joint_v2010_{band}", "flag_clean_joint").alias(f"ssa_v2010_{band}")
                )
        if {"_24h_in_joint_b1999_blue", "_24h_in_joint_b1999_red"}.issubset(temp_cols):
            aop_exprs.append(
                _ang("_24h_in_joint_b1999_blue", 467.0, "_24h_in_joint_b1999_red", 660.0, "flag_clean_joint").alias("aae_b1999_467_660")
            )
        if {"_24h_in_joint_v2010_blue", "_24h_in_joint_v2010_red"}.issubset(temp_cols):
            aop_exprs.append(
                _ang("_24h_in_joint_v2010_blue", 467.0, "_24h_in_joint_v2010_red", 660.0, "flag_clean_joint").alias("aae_v2010_467_660")
            )

    res = joined.with_columns(aop_exprs) if aop_exprs else joined
    return res.drop([c for c in ("_hr_ts", *temp_cols) if c in res.columns])


def _select_canonical_l2_columns(
    df: pl.DataFrame,
    cfg: ScreeningConfig,
    *,
    has_nephe_ctx: bool,
) -> pl.DataFrame:
    """Order and prune L2 output into the shared canonical PSAP or integrated layout."""
    ordered = list(CANONICAL_L2_COLUMN_ORDER)
    if not has_nephe_ctx:
        ordered = [c for c in ordered if c not in _NEPHE_FLAG_COLS]
    if cfg.include_transient_diagnostics:
        ordered.extend(c for c in TRANSIENT_DIAGNOSTIC_COLS if c not in ordered)
    final_cols = [c for c in ordered if c in df.columns]
    return df.select(final_cols)


def process_l1_5_to_l2(
    df_l1_5: pl.DataFrame,
    meteo_df: pl.DataFrame | None = None,
    config: ScreeningConfig | None = None,
    output_path=None,
) -> pl.DataFrame:
    """Apply non-destructive QA/QC screening flags to PSAP L1.5 or joint data.

    Evaluates flow, low-transmittance, 10-min spike, wind-sector/calm-wind,
    separate PSAP/nephelometer blacklists, and decoupled PSAP-only transient
    plume screening without modifying or dropping underlying optical numbers.

    Parameters
    ----------
    df_l1_5 : polars.DataFrame
        PSAP L1.5 (or pre-joined PSAP + Aurora) hourly/minute DataFrame.
    meteo_df : polars.DataFrame or None, optional
        Optional meteorology DataFrame providing ``ws`` (m/s), ``wd`` (deg),
        ``temp`` (deg C or K), ``pressure`` (hPa), and ``has_wd_contam_1m``.
    config : ScreeningConfig or None, optional
        Screening thresholds, blacklists, and output layout controls.
    output_path : str, pathlib.Path, or None, optional
        Optional ``.parquet`` or ``.csv`` output path.

    Returns
    -------
    polars.DataFrame
        L2 DataFrame with boolean screening flags, optional ``qc_flags_hex``,
        and canonical column ordering when ``compact_output=True``.
    """
    cfg = config or ScreeningConfig()
    df = df_l1_5.sort("timestamp")
    has_nephe_ctx = _has_nephe_context(df, cfg)

    if (
        "flow_lpm_q_corrected" not in df.columns
        and any(c in df.columns for c in ("q_corrected", "flow_lpm"))
    ):
        flow_fallback = [pl.col(c).cast(pl.Float64) for c in ("q_corrected", "flow_lpm") if c in df.columns]
        if flow_fallback:
            df = df.with_columns(pl.coalesce(flow_fallback).alias("flow_lpm_q_corrected"))

    if df.is_empty():
        additions = {
            "flag_has_psap": pl.Boolean,
            "flag_has_meteo": pl.Boolean,
            "flag_low_flow": pl.Boolean,
            "flag_tr_low": pl.Boolean,
            "flag_spike_10m": pl.Boolean,
            "flag_wd_contam_1m": pl.Boolean,
            "flag_wd_contam_1h": pl.Boolean,
            "flag_wd_contam": pl.Boolean,
            "flag_ws_low": pl.Boolean,
            "flag_wind_contam": pl.Boolean,
            "flag_non_positive": pl.Boolean,
            "flag_psap_blacklist": pl.Boolean,
            "flag_manual_blacklist": pl.Boolean,
            "flag_base_candidate": pl.Boolean,
            "flag_rapid_transient": pl.Boolean,
            "flag_transient": pl.Boolean,
            "flag_clean_background": pl.Boolean,
            "flag_clean_psap": pl.Boolean,
        }
        if has_nephe_ctx:
            additions.update({
                "flag_has_nephe": pl.Boolean,
                "flag_nephe_blacklist": pl.Boolean,
                "flag_bsc_gt_sca": pl.Boolean,
                "flag_rayleigh_leak": pl.Boolean,
                "flag_had_zero_check": pl.Boolean,
                "flag_had_span_check": pl.Boolean,
                "flag_clean_nephe": pl.Boolean,
                "flag_clean_joint": pl.Boolean,
            })
        missing = {name: dtype for name, dtype in additions.items() if name not in df.columns}
        if missing:
            df = df.with_columns([pl.Series(name, [], dtype=dtype) for name, dtype in missing.items()])
        df = _compute_24h_intensive_aops(df, has_nephe_ctx=has_nephe_ctx)
        if cfg.pack_flags_hex:
            df = encode_flags_hex(df, flag_cols=CANONICAL_FLAG_BITS, out_col="qc_flags_hex", drop_bool_cols=cfg.drop_packed_flags)
        if cfg.compact_output:
            df = _select_canonical_l2_columns(df, cfg, has_nephe_ctx=has_nephe_ctx)
        _save(df, output_path)
        return df

    exprs: list[pl.Expr] = []
    if cfg.enable_flow_screening:
        flow_checks = []
        if "flow_lpm" in df.columns:
            flow_checks.extend([
                (pl.col("flow_lpm") < cfg.min_flow_lpm).fill_null(False),
                pl.col("flow_lpm").is_null(),
            ])
        if "q_corrected" in df.columns:
            flow_checks.append((pl.col("q_corrected") < cfg.min_flow_lpm).fill_null(False))
        if "flow_lpm_q_corrected" in df.columns:
            flow_checks.append((pl.col("flow_lpm_q_corrected") < cfg.min_flow_lpm).fill_null(False))
        exprs.append(pl.any_horizontal(flow_checks).fill_null(False).alias("flag_low_flow") if flow_checks else pl.lit(False).alias("flag_low_flow"))
    else:
        exprs.append(pl.lit(False).alias("flag_low_flow"))

    tr_cols = [f"tr_recomputed_{b}" for b in ("blue", "green", "red") if f"tr_recomputed_{b}" in df.columns]
    if tr_cols:
        exprs.append(pl.any_horizontal([pl.col(c) < cfg.tr_low_threshold for c in tr_cols]).fill_null(False).alias("flag_tr_low"))
    else:
        exprs.append(pl.lit(False).alias("flag_tr_low"))

    if meteo_df is not None and cfg.enable_wind_screening:
        met = meteo_df
        if "timestamp" not in met.columns:
            raise ValueError("meteo_df requires timestamp")
        wd = next((c for c in ("wind_direction", "wd", "wd_vec") if c in met.columns), None)
        ws = next((c for c in ("wind_speed", "ws", "ws_vec") if c in met.columns), None)
        if wd is None or ws is None:
            raise ValueError("meteo_df requires wind_direction/wind_speed, wd/ws, or wd_vec/ws_vec")

        wd_contam_1h_expr = _wd_in_sector_expr(
            wd,
            "timestamp",
            met.schema["timestamp"],
            cfg.wd_contam_sector,
            cfg.wd_contam_sectors,
        )
        wd_contam_1m_expr = (
            pl.col("has_wd_contam_1m").fill_null(False)
            if "has_wd_contam_1m" in met.columns
            else wd_contam_1h_expr
        )
        ws_low_expr = (pl.col(ws) < cfg.min_wind_speed).fill_null(False).alias("flag_ws_low")
        has_meteo_checks = [pl.col(wd).is_not_null(), pl.col(ws).is_not_null()]
        temp_col = next((c for c in ("temp", "temperature") if c in met.columns), None)
        pres_col = next((c for c in ("pressure", "pres") if c in met.columns), None)
        if temp_col is not None:
            has_meteo_checks.append(pl.col(temp_col).is_not_null())
        if pres_col is not None:
            has_meteo_checks.append(pl.col(pres_col).is_not_null())
        has_meteo_expr = pl.all_horizontal(has_meteo_checks).alias("flag_has_meteo")

        select_cols: list[pl.Expr | str] = [
            "timestamp",
            wd_contam_1m_expr.alias("flag_wd_contam_1m"),
            wd_contam_1h_expr.alias("flag_wd_contam_1h"),
            ws_low_expr,
            has_meteo_expr,
        ]
        if cfg.include_meteo_cols:
            drop_existing = [c for c in ("ws", "wd", "temp", "pressure") if c in df.columns]
            if drop_existing:
                df = df.drop(drop_existing)
            select_cols.extend([
                pl.col(ws).cast(pl.Float64).alias("ws"),
                pl.col(wd).cast(pl.Float64).alias("wd"),
            ])
            if temp_col is not None:
                select_cols.append(pl.col(temp_col).cast(pl.Float64).alias("temp"))
            if pres_col is not None:
                select_cols.append(pl.col(pres_col).cast(pl.Float64).alias("pressure"))

        active_wd_col = "flag_wd_contam_1m" if cfg.wd_contam_mode == "1m" else "flag_wd_contam_1h"
        df = df.join(met.select(select_cols), on="timestamp", how="left").with_columns([
            pl.col("flag_wd_contam_1m").fill_null(False),
            pl.col("flag_wd_contam_1h").fill_null(False),
            pl.col("flag_ws_low").fill_null(False),
            pl.col("flag_has_meteo").fill_null(False),
        ]).with_columns([
            pl.col(active_wd_col).alias("flag_wd_contam"),
            (pl.col(active_wd_col) | pl.col("flag_ws_low")).alias("flag_wind_contam"),
        ])
    else:
        df = df.with_columns([
            pl.lit(False).alias("flag_wd_contam_1m"),
            pl.lit(False).alias("flag_wd_contam_1h"),
            pl.lit(False).alias("flag_wd_contam"),
            pl.lit(False).alias("flag_ws_low"),
            pl.lit(False).alias("flag_wind_contam"),
            pl.lit(False).alias("flag_has_meteo"),
        ])

    df = df.with_columns(exprs)
    psap_bl_series = _eval_blacklist(df, (cfg.psap_blacklist, cfg.manual_blacklist), "flag_psap_blacklist")
    bl_cols: list[pl.Series] = [psap_bl_series]
    if not cfg.compact_output:
        bl_cols.append(psap_bl_series.alias("flag_manual_blacklist"))
    if has_nephe_ctx:
        bl_cols.append(_eval_blacklist(df, (cfg.nephe_blacklist,), "flag_nephe_blacklist"))
    df = df.with_columns(bl_cols)

    # Strictly PSAP-only green absorption column (never Aurora-dependent)
    signal_col_name = next((c for c in PSAP_SCREENING_SIGNAL_CANDIDATES if c in df.columns), None)

    has_psap = pl.all_horizontal([pl.col(c).is_not_null() for c in tr_cols]) if tr_cols else pl.lit(True)
    if signal_col_name is not None:
        sig_expr = pl.col(signal_col_name).cast(pl.Float64)
        has_psap = has_psap & sig_expr.is_not_null() & sig_expr.is_finite()

    flag_spike_10m = pl.col("spike_10m").fill_null(False) if "spike_10m" in df.columns else pl.lit(False)
    flag_non_positive = (pl.col(signal_col_name).cast(pl.Float64) <= 0.0).fill_null(False) if signal_col_name is not None else pl.lit(False)

    base_candidate = (
        has_psap
        & (~flag_spike_10m)
        & (~pl.col("flag_low_flow"))
        & (~pl.col("flag_wind_contam"))
        & (~pl.col("flag_psap_blacklist"))
    )
    if meteo_df is not None and cfg.enable_wind_screening:
        base_candidate = base_candidate & pl.col("flag_has_meteo")

    df = df.with_columns([
        has_psap.fill_null(False).alias("flag_has_psap"),
        flag_spike_10m.alias("flag_spike_10m"),
        flag_non_positive.alias("flag_non_positive"),
        base_candidate.fill_null(False).alias("flag_base_candidate"),
    ])

    if cfg.enable_transient_screening and signal_col_name is not None:
        psap_presence_cols = [
            c
            for c in dict.fromkeys((
                "spot_id", "n_valid", "flow_lpm", "flow_lpm_q_corrected", "q_corrected", "fq", "spike_10m",
                *(f"tr_recomputed_{b}" for b in ("blue", "green", "red")),
                *(f"tr_{b}" for b in ("blue", "green", "red")),
                *(f"sigma_0_{b}" for b in ("blue", "green", "red")),
                *(f"sigma_0_{b}_q_corrected" for b in ("blue", "green", "red")),
                *(f"sigma_0_q_corrected_{b}" for b in ("blue", "green", "red")),
                *(f"sigma_b1999_nsc_{b}" for b in ("blue", "green", "red")),
                signal_col_name,
            ))
            if c in df.columns
        ]
        # Exclude pure Nephe-only padded timestamps where all PSAP-native columns are null
        psap_present_df = (
            df.filter(pl.any_horizontal([pl.col(c).is_not_null() for c in psap_presence_cols]))
            if psap_presence_cols
            else df
        )
        transient_res = detect_rapid_transients(
            psap_present_df.select(["timestamp", signal_col_name, "flag_base_candidate"]),
            cfg,
            signal_col=signal_col_name,
            include_diagnostics=cfg.include_transient_diagnostics,
        )
        diag_cols = [c for c in TRANSIENT_DIAGNOSTIC_COLS if cfg.include_transient_diagnostics and c in transient_res.columns]
        drop_existing = [c for c in (*diag_cols, "flag_rapid_transient") if c in df.columns]
        if drop_existing:
            df = df.drop(drop_existing)
        df = df.join(
            transient_res.select(["timestamp", *diag_cols, "flag_rapid_transient"]),
            on="timestamp",
            how="left",
        ).with_columns(pl.col("flag_rapid_transient").fill_null(False))
        transient = pl.col("flag_rapid_transient")
    else:
        df = df.with_columns(pl.lit(False).alias("flag_rapid_transient"))
        transient = pl.lit(False)

    clean_psap = pl.col("flag_base_candidate") & (~transient)
    if cfg.enable_tr_screening:
        clean_psap = clean_psap & (~pl.col("flag_tr_low"))

    out_cols: list[pl.Expr] = [clean_psap.fill_null(False).alias("flag_clean_psap")]
    if not cfg.compact_output:
        out_cols.extend([
            transient.alias("flag_transient"),
            clean_psap.fill_null(False).alias("flag_clean_background"),
        ])

    if has_nephe_ctx:
        nephe_sca_cols = [
            next((c for c in (f"sca_{wl}", f"SCA{wl}_L2") if c in df.columns), None)
            for wl in (450, 525, 635)
        ]
        if all(nephe_sca_cols):
            flag_has_nephe = pl.all_horizontal(
                [pl.col(c).is_not_null() & pl.col(c).is_finite() for c in nephe_sca_cols if c is not None]
            ).fill_null(False)
        else:
            flag_has_nephe = pl.lit(False)

        if "flag_bsc_gt_sca" in df.columns:
            flag_bsc_gt_sca = pl.col("flag_bsc_gt_sca").fill_null(False)
        else:
            bsc_checks = []
            for wl in (450, 525, 635):
                sc = next((c for c in (f"sca_{wl}", f"SCA{wl}_L2") if c in df.columns), None)
                bc = next((c for c in (f"bsc_{wl}", f"BSC{wl}_L2") if c in df.columns), None)
                if sc and bc:
                    bsc_checks.append((pl.col(bc) > pl.col(sc)).fill_null(False))
            flag_bsc_gt_sca = pl.any_horizontal(bsc_checks).fill_null(False) if bsc_checks else pl.lit(False)

        if "flag_rayleigh_leak" in df.columns:
            flag_rayleigh_leak = pl.col("flag_rayleigh_leak").fill_null(False)
        elif "is_rayleigh_leak_suspect" in df.columns:
            flag_rayleigh_leak = pl.col("is_rayleigh_leak_suspect").fill_null(False)
        else:
            flag_rayleigh_leak = pl.lit(False)

        clean_nephe = (
            flag_has_nephe
            & (~flag_spike_10m)
            & (~transient)
            & (~pl.col("flag_wind_contam"))
            & (~pl.col("flag_nephe_blacklist"))
            & (~flag_bsc_gt_sca)
            & (~flag_rayleigh_leak)
        )
        if "l2_qc_flag" in df.columns:
            clean_nephe = clean_nephe & (pl.col("l2_qc_flag").fill_null(0) == 0)
        if meteo_df is not None and cfg.enable_wind_screening:
            clean_nephe = clean_nephe & pl.col("flag_has_meteo")

        had_zero_expr = (
            (pl.col("n_zero_rows") > 0).fill_null(False)
            if "n_zero_rows" in df.columns
            else (pl.col("flag_had_zero_check").fill_null(False) if "flag_had_zero_check" in df.columns else pl.lit(False))
        )
        had_span_expr = (
            (pl.col("n_span_rows") > 0).fill_null(False)
            if "n_span_rows" in df.columns
            else (pl.col("flag_had_span_check").fill_null(False) if "flag_had_span_check" in df.columns else pl.lit(False))
        )
        out_cols.extend([
            flag_has_nephe.alias("flag_has_nephe"),
            flag_bsc_gt_sca.alias("flag_bsc_gt_sca"),
            flag_rayleigh_leak.alias("flag_rayleigh_leak"),
            had_zero_expr.alias("flag_had_zero_check"),
            had_span_expr.alias("flag_had_span_check"),
            clean_nephe.fill_null(False).alias("flag_clean_nephe"),
        ])

    df = df.with_columns(out_cols)
    if has_nephe_ctx:
        df = df.with_columns((pl.col("flag_clean_psap") & pl.col("flag_clean_nephe")).alias("flag_clean_joint"))
        # Null downstream joint absorption where BSC shutter-stick invalidated Nephe while keeping sca/bsc intact.
        bsc_mask_exprs = [
            pl.when(pl.col("flag_bsc_gt_sca")).then(None).otherwise(pl.col(col)).alias(col)
            for prefix in ("sigma_b1999", "sigma_v2010")
            for band in ("blue", "green", "red")
            if (col := f"{prefix}_{band}") in df.columns
        ]
        if bsc_mask_exprs:
            df = df.with_columns(bsc_mask_exprs)

    # Derive all intensive AOPs strictly AFTER flag_clean_* and flag_bsc_gt_sca masking.
    df = _compute_24h_intensive_aops(df, has_nephe_ctx=has_nephe_ctx)

    if cfg.pack_flags_hex:
        df = encode_flags_hex(
            df,
            flag_cols=CANONICAL_FLAG_BITS,
            out_col="qc_flags_hex",
            drop_bool_cols=cfg.drop_packed_flags,
        )

    if cfg.compact_output:
        df = _select_canonical_l2_columns(df, cfg, has_nephe_ctx=has_nephe_ctx)

    _save(df, output_path)
    return df
