"""PSAP spot tracking, counter-based transmittance, and absorption inversion.

Implements filter-spot segmentation, modulo-2^40 photon counter unwrapping,
phase-locked filter transmittance (``tr_recomputed_*``), Beer-Lambert light
absorption coefficients (``sigma_0_*`` in Mm^-1) at 1-hour or 1-minute
resolution, scattering wavelength interpolation, Bond et al. (1999) and
Virkkula (2010) filter-loading/scattering corrections, single-scattering
albedo (SSA), and scattering/absorption Angstrom exponents (SAE/AAE).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal

import numpy as np
import polars as pl

from .pipeline import _save

BANDS = ("blue", "green", "red")
BAND_WAVELENGTHS_NM: dict[str, int] = {"blue": 467, "green": 530, "red": 660}
AURORA_TO_PSAP_MAP: tuple[tuple[int, int, str], ...] = (
    (450, 467, "blue"),
    (525, 530, "green"),
    (635, 660, "red"),
)
MOD_40BIT = 1 << 40
HALF_40BIT = 1 << 39
VIRKKULA2010_PARAMS: dict[str, dict[str, float]] = {
    "blue": {"k0": 0.377, "k1": -0.640, "h0": 1.16, "h1": -0.63, "s": 0.015},  # 467 nm
    "green": {"k0": 0.358, "k1": -0.640, "h0": 1.17, "h1": -0.71, "s": 0.017},  # 530 nm
    "red": {"k0": 0.352, "k1": -0.674, "h0": 1.14, "h1": -0.72, "s": 0.022},  # 660 nm
}


@dataclass(frozen=True)
class AbsorptionConfig:
    """Configuration for PSAP absorption inversion and scattering corrections.

    Attributes
    ----------
    spot_area_mm2 : float, optional
        Effective filter spot area in mm^2 (default 17.81 mm^2 for standard
        4.76 mm punch; 18.9 mm^2 for Dome C).
    min_spot_separation_hours : float, optional
        Minimum elapsed time (hours) required between consecutive filter spot
        change detections.
    spot_jump_threshold : float, optional
        Minimum upward step jump in firmware green transmittance triggering a
        new filter spot (dimensionless).
    loading_correction : {'bond1999', 'virkkula2010', 'none'}, optional
        Filter-loading and cross-sensitivity correction scheme applied during
        L1-to-L1.5 processing.
    bond_k1 : float, optional
        Bond et al. (1999) / Ogren (2010) transmittance slope parameter.
    bond_k2 : float, optional
        Bond et al. (1999) / Ogren (2010) transmittance intercept parameter.
    virkkula_k : dict or None, optional
        Legacy optional mapping of per-band linear correction factors.
    min_flow_lpm : float, optional
        Minimum valid PSAP sample flow rate (L/min).
    bond_s : float, optional
        Bond et al. (1999) apparent-absorption scattering fraction (dimensionless).
    virkkula_params : dict or None, optional
        Optional override mapping for Virkkula (2010) 5-parameter table
        (``k0``, ``k1``, ``h0``, ``h1``, ``s`` per band).
    v2010_max_iter : int, optional
        Maximum fixed-point iterations for Virkkula (2010) SSA convergence.
    v2010_tol : float, optional
        Convergence tolerance on iterative ``sigma_v2010_*`` updates (Mm^-1).
    """

    spot_area_mm2: float = 17.81
    min_spot_separation_hours: float = 3.0
    spot_jump_threshold: float = 0.03
    loading_correction: Literal["bond1999", "virkkula2010", "none"] = "bond1999"
    bond_k1: float = 1.5557
    bond_k2: float = 1.0227
    virkkula_k: dict[str, tuple[float, float]] | None = None
    min_flow_lpm: float = 0.5
    bond_s: float = 0.0164
    virkkula_params: dict[str, dict[str, float]] | None = None
    v2010_max_iter: int = 10
    v2010_tol: float = 1e-5

    @classmethod
    def dome_c_default(cls) -> "AbsorptionConfig":
        """Return the Dome C PSAP preset with 18.9 mm^2 effective spot area.

        Uses the Dome C empirical spot area (4.9 mm diameter; Virkkula et al.,
        2022) and Bond et al. (1999) defaults.

        Returns
        -------
        AbsorptionConfig
            Dome C preset instance.
        """
        return cls(spot_area_mm2=18.9)


def _add_spot_tracking(df: pl.DataFrame, cfg: AbsorptionConfig) -> pl.DataFrame:
    if "spot_id" in df.columns:
        ids = df["spot_id"].to_list()
        if "_is_spot_transition" not in df.columns:
            per_spot_count: dict[int, int] = {}
            transitions = []
            for spot in ids:
                pos = per_spot_count.get(spot, 0)
                transitions.append(pos < 2)
                per_spot_count[spot] = pos + 1
            df = df.with_columns(pl.Series("_is_spot_transition", transitions, dtype=pl.Boolean))
        return df
    tr_values = df.get_column("tr_green").to_list() if "tr_green" in df.columns else [None] * df.height
    times = df["timestamp"].to_list()
    raw_changes = []
    last_valid = None
    for i, value in enumerate(tr_values):
        raw_changes.append(i == 0 or (value is not None and last_valid is not None and value - last_valid > cfg.spot_jump_threshold and value >= .85))
        if value is not None:
            last_valid = value
    accepted, last_change = [], None
    for i, is_change in enumerate(raw_changes):
        if is_change and (last_change is None or (times[i] - times[last_change]).total_seconds() >= cfg.min_spot_separation_hours * 3600):
            accepted.append(i)
            last_change = i
    is_new = [i in set(accepted) for i in range(df.height)]
    spot_ids, current = [], 0
    for change in is_new:
        current += int(change)
        spot_ids.append(current)
    # Exclude the first two records of every spot, matching the original
    # transition mask used to avoid counter discontinuities after a filter swap.
    per_spot_count: dict[int, int] = {}
    transition = []
    for spot in spot_ids:
        position = per_spot_count.get(spot, 0)
        transition.append(position < 2)
        per_spot_count[spot] = position + 1
    return df.with_columns(
        pl.Series("is_new_filter", is_new, dtype=pl.Boolean),
        pl.Series("spot_id", spot_ids, dtype=pl.UInt32),
        pl.Series("_is_spot_transition", transition, dtype=pl.Boolean),
    )


def _counter_expr(column: str) -> pl.Expr:
    # Wrap-around arithmetic handles 40-bit unsigned integrator rollovers.
    delta = pl.col(column).cast(pl.Int64).diff()
    return ((delta % MOD_40BIT) + MOD_40BIT) % MOD_40BIT


def _prepare_counter_data(df: pl.DataFrame, cfg: AbsorptionConfig) -> pl.DataFrame:
    dt = (pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_microseconds() / 1_000_000.0
    df = df.with_columns(dt.alias("step_dt_seconds"))
    exprs = []
    for band in BANDS:
        delta_sample = _counter_expr(f"{band}_ad_sample")
        delta_ref = _counter_expr(f"{band}_ad_ref")
        # Require continuous 1-min steps (< HALF_40BIT rejects reset jumps).
        valid = (
            (pl.col("spot_id") == pl.col("spot_id").shift(1))
            & (~pl.col("_is_spot_transition"))
            & pl.col("step_dt_seconds").is_between(30., 90.)
            & (pl.col("flow_lpm") > cfg.min_flow_lpm)
            & (delta_sample > 0) & (delta_ref > 0)
            & (delta_sample < HALF_40BIT) & (delta_ref < HALF_40BIT)
            & pl.col(f"tr_{band}").is_between(.10, 1.05)
        )
        exprs.extend([
            pl.when(valid).then(delta_sample).otherwise(None).alias(f"_dsig_{band}"),
            pl.when(valid).then(delta_ref).otherwise(None).alias(f"_dref_{band}"),
            pl.when(valid).then(delta_sample.cast(pl.Float64) / delta_ref.cast(pl.Float64)).otherwise(None).alias(f"_ratio_{band}"),
        ])
    return df.with_columns(exprs)


def _recompute_transmittance(df: pl.DataFrame) -> pl.DataFrame:
    r0s = []
    for band in BANDS:
        # Phase-lock baseline r0 to firmware Tr across stable low-loading min.
        normalized = pl.col(f"_ratio_{band}") / pl.col(f"tr_{band}")
        stable = (
            pl.col(f"_ratio_{band}").is_not_null()
            & pl.col(f"tr_{band}").is_between(.70, 1.02)
            & ((pl.col(f"tr_{band}") - pl.col(f"tr_{band}").shift(1)).abs() <= .002)
        )
        stats = df.with_columns(stable.alias("_stable")).group_by("spot_id").agg([
            pl.col("_stable").sum().alias("_stable_n"),
            pl.when(pl.col("_stable")).then(normalized).otherwise(None).median().alias("_r0_stable"),
            normalized.median().alias("_r0_all"),
        ]).select([
            "spot_id", pl.when(pl.col("_stable_n") >= 10).then(pl.col("_r0_stable")).otherwise(pl.col("_r0_all")).alias(f"_r0_{band}")
        ])
        r0s.append(stats)
    for stats in r0s:
        df = df.join(stats, on="spot_id", how="left")
    exprs = []
    for band in BANDS:
        value = pl.col(f"_ratio_{band}") / pl.col(f"_r0_{band}")
        valid = value.is_finite() & value.is_between(.10, 1.05) & ((value - pl.col(f"tr_{band}")).abs() <= .015)
        exprs.append(pl.when(valid).then(value).otherwise(None).alias(f"tr_recomputed_{band}"))
    return df.with_columns(exprs)


def _add_sigma_1m(df: pl.DataFrame, spot_area_m2: float, cfg: AbsorptionConfig) -> pl.DataFrame:
    # Convert flow (L/min) and dt (s) to sampled air volume in m^3.
    volume = pl.col("flow_lpm").cast(pl.Float64) * (1e-3 / 60.) * pl.col("step_dt_seconds")
    valid_base = (
        (pl.col("spot_id") == pl.col("spot_id").shift(1))
        & (~pl.col("_is_spot_transition"))
        & pl.col("step_dt_seconds").is_between(30., 90.)
        & (pl.col("flow_lpm") > cfg.min_flow_lpm) & (volume > 0)
    )
    exprs = []
    for band in BANDS:
        curr, prev = pl.col(f"tr_recomputed_{band}"), pl.col(f"tr_recomputed_{band}").shift(1)
        valid = valid_base & curr.is_not_null() & prev.is_not_null() & (curr > .10) & (prev > .10)
        # Beer-Lambert attenuation scaled by 1e6 gives sigma_0 in Mm^-1.
        exprs.append(pl.when(valid).then(spot_area_m2 / volume * (prev.log() - curr.log()) * 1e6).otherwise(None).alias(f"sigma_0_{band}"))
    return df.with_columns(exprs)


def _add_sigma_1h(df: pl.DataFrame, spot_area_m2: float, cfg: AbsorptionConfig) -> pl.DataFrame:
    """Integrate raw 40-bit detector increments in hourly bins, then invert Tr."""
    one_minute = _add_sigma_1m(df, spot_area_m2, cfg)
    one_minute = one_minute.with_columns(
        pl.col("sigma_0_green").rolling_mean(window_size=10, min_samples=5).over("spot_id").alias("_s0_10m_ref_green")
    )
    # Retain low-flow/pump-off minutes so hourly rows remain non-destructive for
    # downstream flag_low_flow screening; counter sums and _r0 stay > min_flow_lpm only.
    valid_minutes = one_minute.filter(
        pl.col("step_dt_seconds").is_between(30., 90.)
        & pl.col("flow_lpm").is_not_null()
    )
    if valid_minutes.is_empty():
        return pl.DataFrame(schema={"timestamp": pl.Datetime("us"), "n_valid": pl.UInt32, "spot_id": pl.UInt32,
                                    "flow_lpm": pl.Float64, "tr_blue": pl.Float64, "tr_green": pl.Float64,
                                    "tr_red": pl.Float64, "tr_recomputed_blue": pl.Float64,
                                    "tr_recomputed_green": pl.Float64, "tr_recomputed_red": pl.Float64,
                                    "sigma_0_blue": pl.Float64, "sigma_0_green": pl.Float64,
                                    "sigma_0_red": pl.Float64, "spike_10m": pl.Boolean})
    aggregations = [
        pl.col("tr_recomputed_green").drop_nulls().len().cast(pl.UInt32).alias("n_valid"),
        pl.col("flow_lpm").mean().alias("flow_lpm"),
        pl.col("spot_id").last().alias("spot_id"),
        (pl.col("spot_id").min() == pl.col("spot_id").max()).alias("_spot_consistent"),
        pl.col("_s0_10m_ref_green").drop_nulls().max().alias("_s0_10m_max_green"),
    ]
    for band in BANDS:
        aggregations.extend([
            pl.col(f"_dsig_{band}").sum().cast(pl.Float64).alias(f"_hourly_sig_{band}"),
            pl.col(f"_dref_{band}").sum().cast(pl.Float64).alias(f"_hourly_ref_{band}"),
            pl.col(f"_r0_{band}").drop_nulls().median().alias(f"_r0_{band}"),
            pl.col(f"tr_{band}").drop_nulls().median().alias(f"_firmware_tr_{band}"),
        ])
    hourly = valid_minutes.group_by_dynamic("timestamp", every="1h", period="1h", closed="left", label="left").agg(aggregations).sort("timestamp")
    tr_exprs = []
    for band in BANDS:
        ratio = (pl.col(f"_hourly_sig_{band}") / pl.col(f"_hourly_ref_{band}")) / pl.col(f"_r0_{band}")
        valid = (
            (pl.col(f"_hourly_sig_{band}") > 0) & (pl.col(f"_hourly_ref_{band}") > 0)
            & ratio.is_between(.10, 1.05)
            & ((ratio - pl.col(f"_firmware_tr_{band}")).abs() <= .015)
        )
        tr_exprs.extend([
            pl.when(valid).then(ratio).otherwise(None).alias(f"tr_recomputed_{band}"),
            pl.col(f"_firmware_tr_{band}").alias(f"tr_{band}"),
        ])
    hourly = hourly.with_columns(tr_exprs).with_columns(
        (.5 * (pl.col("flow_lpm") + pl.col("flow_lpm").shift(1))).alias("_flow_eff_lpm")
    ).with_columns((pl.col("_flow_eff_lpm") * 1e-3 * 60.).alias("_volume_1h"))
    dt = (pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_seconds()
    valid_hour = (
        (pl.col("n_valid") >= 30) & (pl.col("n_valid").shift(1) >= 30)
        & (pl.col("flow_lpm") > cfg.min_flow_lpm) & (pl.col("flow_lpm").shift(1) > cfg.min_flow_lpm)
        & pl.col("_spot_consistent") & pl.col("_spot_consistent").shift(1)
        & (pl.col("spot_id") == pl.col("spot_id").shift(1)) & (dt == 3600.)
        & (pl.col("_volume_1h") > 0)
    )
    sigmas = []
    for band in BANDS:
        curr, prev = pl.col(f"tr_recomputed_{band}"), pl.col(f"tr_recomputed_{band}").shift(1)
        valid = valid_hour & curr.is_not_null() & prev.is_not_null() & (curr > .10) & (prev > .10)
        sigmas.append(pl.when(valid).then(spot_area_m2 / pl.col("_volume_1h") * (prev.log() - curr.log()) * 1e6).otherwise(None).alias(f"sigma_0_{band}"))
    hourly = hourly.with_columns(sigmas)
    hourly = hourly.with_columns(
        ((pl.col("_s0_10m_max_green") > 10. * pl.col("sigma_0_green")) & (pl.col("sigma_0_green") > 0)).fill_null(False).alias("spike_10m")
    )
    return hourly.drop([c for c in (
        "_spot_consistent", "_s0_10m_max_green", "_flow_eff_lpm", "_volume_1h",
        *[f"_hourly_{kind}_{band}" for kind in ("sig", "ref") for band in BANDS],
        *[f"_r0_{band}" for band in BANDS], *[f"_firmware_tr_{band}" for band in BANDS],
    ) if c in hourly.columns])


def _resolve_sigma0_col(df: pl.DataFrame, band: str) -> str | None:
    for col in (f"sigma_0_{band}_q_corrected", f"sigma_0_q_corrected_{band}", f"sigma_0_{band}"):
        if col in df.columns:
            return col
    return None


def _resolve_tr_col(df: pl.DataFrame, band: str) -> str | None:
    for col in (f"tr_recomputed_{band}", f"tr_{band}"):
        if col in df.columns:
            return col
    return None


def _resolve_sca_col(df: pl.DataFrame, band: str) -> str | None:
    wl = BAND_WAVELENGTHS_NM[band]
    for col in (f"sca_{wl}_interp", f"sca_{wl}", f"sca_{band}"):
        if col in df.columns:
            return col
    return None


def _finite_expr(expr: pl.Expr) -> pl.Expr:
    val = expr.cast(pl.Float64).fill_nan(None)
    return pl.when(val.is_finite()).then(val).otherwise(None)


def _pairwise_sae_expr(df: pl.DataFrame, wl_a: int, wl_b: int) -> pl.Expr | None:
    col_a, col_b = f"sca_{wl_a}", f"sca_{wl_b}"
    if col_a in df.columns and col_b in df.columns:
        sa, sb = pl.col(col_a).cast(pl.Float64), pl.col(col_b).cast(pl.Float64)
        denom = math.log(wl_a / wl_b)
        return pl.when(sa.is_finite() & sb.is_finite() & (sa > 0.0) & (sb > 0.0)).then(-(sa / sb).log() / denom).otherwise(None)
    return None


def interpolate_scattering_to_psap(
    df: pl.DataFrame,
    clamp_sae: tuple[float, float] = (-1.0, 3.0),
    default_sae: float = 1.3,
) -> pl.DataFrame:
    """Interpolate Aurora 3000 L2 scattering to PSAP center wavelengths.

    Maps nephelometer scattering coefficients (450, 525, 635 nm in Mm^-1) onto
    PSAP nominal wavelengths (467, 530, 660 nm) via Angstrom power-law scaling
    ``sca_dst = sca_src * (dst_wl / src_wl) ** (-SAE)`` while preserving native
    ``sca_*`` and ``bsc_*`` columns. Effective SAE is computed strictly on the
    fly from truncation-corrected L2 ``sca_450/525/635`` values (ignoring any
    pre-computed or pre-truncation SAE columns):

    - ``450 -> 467 nm``: ``pairwise(450, 525)`` -> ``pairwise(450, 635)`` -> ``default_sae``
    - ``525 -> 530 nm``: ``pairwise(525, 635)`` -> ``pairwise(450, 525)`` -> ``pairwise(450, 635)`` -> ``default_sae``
    - ``635 -> 660 nm``: ``pairwise(525, 635)`` -> ``pairwise(450, 635)`` -> ``default_sae``

    Parameters
    ----------
    df : polars.DataFrame
        DataFrame containing Aurora ``sca_450/525/635`` or ``SCA*_L2``
        scattering coefficients (Mm^-1).
    clamp_sae : tuple of (float, float), optional
        Lower and upper bounds ``(min_sae, max_sae)`` applied to the effective
        Scattering Angstrom Exponent (dimensionless).
    default_sae : float, optional
        Fallback Angstrom exponent when multi-wavelength SAE pairs are missing.

    Returns
    -------
    polars.DataFrame
        DataFrame augmented with normalized ``sca_*``/``bsc_*`` and
        ``sca_467_interp``, ``sca_530_interp``, ``sca_660_interp`` (Mm^-1).
    """
    out = df
    normalize_exprs: list[pl.Expr] = []
    for src_wl in (450, 525, 635):
        if f"sca_{src_wl}" not in out.columns and f"SCA{src_wl}_L2" in out.columns:
            normalize_exprs.append(pl.col(f"SCA{src_wl}_L2").cast(pl.Float64).alias(f"sca_{src_wl}"))
        if f"bsc_{src_wl}" not in out.columns and f"BSC{src_wl}_L2" in out.columns:
            normalize_exprs.append(pl.col(f"BSC{src_wl}_L2").cast(pl.Float64).alias(f"bsc_{src_wl}"))
    if normalize_exprs:
        out = out.with_columns(normalize_exprs)

    pair_candidates: dict[int, tuple[tuple[int, int], ...]] = {
        450: ((450, 525), (450, 635)),
        525: ((525, 635), (450, 525), (450, 635)),
        635: ((525, 635), (450, 635)),
    }
    lo, hi = float(clamp_sae[0]), float(clamp_sae[1])
    interp_exprs: list[pl.Expr] = []
    for src_wl, dst_wl, _ in AURORA_TO_PSAP_MAP:
        src_col = f"sca_{src_wl}"
        if src_col not in out.columns:
            continue
        candidates: list[pl.Expr] = []
        for wl_a, wl_b in pair_candidates[src_wl]:
            pw = _pairwise_sae_expr(out, wl_a, wl_b)
            if pw is not None:
                candidates.append(_finite_expr(pw))
        candidates.append(pl.lit(float(default_sae), dtype=pl.Float64))
        sae_eff = pl.coalesce(candidates).clip(lo, hi)
        ratio = float(dst_wl) / float(src_wl)
        sca_src = pl.col(src_col).cast(pl.Float64)
        interp_exprs.append(
            pl.when(sca_src.is_finite())
            .then(sca_src * (pl.lit(ratio, dtype=pl.Float64).pow(-sae_eff)))
            .otherwise(None)
            .alias(f"sca_{dst_wl}_interp")
        )
    return out.with_columns(interp_exprs) if interp_exprs else out


def apply_bond1999_correction(df: pl.DataFrame, config: AbsorptionConfig | None = None) -> pl.DataFrame:
    """Apply Bond et al. (1999) and Ogren (2010) loading and scattering corrections.

    Computes loading-corrected but scattering-uncorrected absorption
    ``sigma_b1999_nsc_* = sigma_0_* / (k1 * Tr + k2)`` (Mm^-1). When matched
    scattering columns are present, subtracts apparent scattering cross-talk
    ``sigma_b1999_* = sigma_b1999_nsc_* - s * sca_*_interp`` and derives
    single-scattering albedo ``ssa_b1999_*``.

    Parameters
    ----------
    df : polars.DataFrame
        DataFrame with raw/flow-calibrated PSAP ``sigma_0_*`` (Mm^-1),
        transmittance ``tr_*``, and optional interpolated scattering.
    config : AbsorptionConfig or None, optional
        Parameters supplying ``bond_k1``, ``bond_k2``, and ``bond_s``.

    Returns
    -------
    polars.DataFrame
        DataFrame augmented with ``sigma_b1999_nsc_*`` and, where scattering is
        available, ``sigma_b1999_*`` (Mm^-1) and ``ssa_b1999_*`` (dimensionless).
    """
    cfg = config or AbsorptionConfig()
    if df.is_empty():
        empty_exprs: list[pl.Expr] = []
        for band in BANDS:
            if _resolve_sigma0_col(df, band) and _resolve_tr_col(df, band):
                empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias(f"sigma_b1999_nsc_{band}"))
                if _resolve_sca_col(df, band):
                    empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias(f"sigma_b1999_{band}"))
                    empty_exprs.append(pl.lit(None, dtype=pl.Float64).alias(f"ssa_b1999_{band}"))
        return df.with_columns(empty_exprs) if empty_exprs else df

    nsc_exprs: list[pl.Expr] = []
    valid_bands: list[str] = []
    for band in BANDS:
        s0_col = _resolve_sigma0_col(df, band)
        tr_col = _resolve_tr_col(df, band)
        if not (s0_col and tr_col):
            continue
        s0 = pl.col(s0_col).cast(pl.Float64)
        tr = pl.col(tr_col).cast(pl.Float64)
        denom = float(cfg.bond_k1) * tr + float(cfg.bond_k2)
        nsc_exprs.append(
            pl.when(s0.is_finite() & tr.is_finite() & (denom > 0.0))
            .then(s0 / denom)
            .otherwise(None)
            .alias(f"sigma_b1999_nsc_{band}")
        )
        valid_bands.append(band)

    out = df.with_columns(nsc_exprs) if nsc_exprs else df
    sc_exprs: list[pl.Expr] = []
    for band in valid_bands:
        sca_col = _resolve_sca_col(out, band)
        if sca_col is None:
            continue
        sca = pl.col(sca_col).cast(pl.Float64)
        nsc = pl.col(f"sigma_b1999_nsc_{band}")
        sigma_b = (
            pl.when(nsc.is_finite() & sca.is_finite())
            .then(nsc - float(cfg.bond_s) * sca)
            .otherwise(None)
        )
        sc_exprs.append(sigma_b.alias(f"sigma_b1999_{band}"))
        sc_exprs.append(
            pl.when(sca.is_finite() & sigma_b.is_finite() & (sca > 0.0) & ((sca + sigma_b) > 0.0))
            .then(sca / (sca + sigma_b))
            .otherwise(None)
            .alias(f"ssa_b1999_{band}")
        )
    return out.with_columns(sc_exprs) if sc_exprs else out


def apply_virkkula2010_correction(df: pl.DataFrame, config: AbsorptionConfig | None = None) -> pl.DataFrame:
    """Apply Virkkula (2010, Table 1) iterative loading and scattering correction.

    Solves the coupled nonlinear equation relating true absorption ``sigma_ap``
    (Mm^-1), raw attenuation ``sigma_0`` (Mm^-1), transmittance ``Tr``, and
    single-scattering albedo ``omega_0 = sca / (sca + sigma_ap)`` via fixed-point
    iteration for each PSAP wavelength (467, 530, 660 nm).

    Parameters
    ----------
    df : polars.DataFrame
        DataFrame with ``sigma_0_*`` (Mm^-1), ``tr_*``, and matched scattering
        coefficients ``sca_*_interp`` or ``sca_*`` (Mm^-1).
    config : AbsorptionConfig or None, optional
        Supplies ``virkkula_params``, ``v2010_max_iter``, and ``v2010_tol``.

    Returns
    -------
    polars.DataFrame
        DataFrame augmented with ``sigma_v2010_*`` (Mm^-1) and ``ssa_v2010_*``
        (dimensionless).
    """
    cfg = config or AbsorptionConfig()
    params_map = cfg.virkkula_params or VIRKKULA2010_PARAMS
    max_iter = max(int(cfg.v2010_max_iter), 1)
    tol = float(cfg.v2010_tol)
    if df.is_empty():
        empty_exprs = [
            expr
            for band in BANDS
            if _resolve_sigma0_col(df, band) and _resolve_tr_col(df, band)
            for expr in (
                pl.lit(None, dtype=pl.Float64).alias(f"sigma_v2010_{band}"),
                pl.lit(None, dtype=pl.Float64).alias(f"ssa_v2010_{band}"),
            )
        ]
        return df.with_columns(empty_exprs) if empty_exprs else df

    n = df.height
    new_series: list[pl.Series] = []
    for band in BANDS:
        s0_col = _resolve_sigma0_col(df, band)
        tr_col = _resolve_tr_col(df, band)
        if not (s0_col and tr_col and band in params_map):
            continue
        sca_col = _resolve_sca_col(df, band)
        if sca_col is None:
            new_series.append(pl.Series(f"sigma_v2010_{band}", [None] * n, dtype=pl.Float64))
            new_series.append(pl.Series(f"ssa_v2010_{band}", [None] * n, dtype=pl.Float64))
            continue

        s0 = df[s0_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
        tr = df[tr_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
        sca = df[sca_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
        valid = np.isfinite(s0) & np.isfinite(tr) & (tr > 0.0) & np.isfinite(sca)

        sigma_ap = np.full(n, np.nan, dtype=np.float64)
        ssa_out = np.full(n, np.nan, dtype=np.float64)
        if valid.any():
            b1999_col = f"sigma_b1999_{band}"
            if b1999_col in df.columns:
                b1999_arr = df[b1999_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                sigma_init = np.where(
                    np.isfinite(b1999_arr[valid]),
                    b1999_arr[valid],
                    (s0[valid] / (float(cfg.bond_k1) * tr[valid] + float(cfg.bond_k2))) - float(cfg.bond_s) * sca[valid],
                )
            else:
                sigma_init = (s0[valid] / (float(cfg.bond_k1) * tr[valid] + float(cfg.bond_k2))) - float(cfg.bond_s) * sca[valid]

            s0_v, sca_v = s0[valid], sca[valid]
            ln_tr_v = np.log(tr[valid])
            denom0 = sca_v + np.maximum(sigma_init, 0.0)
            w0 = np.where((sca_v > 0.0) & (denom0 > 0.0), np.clip(sca_v / denom0, 0.0, 1.0), 0.95)
            sigma_cur = sigma_init.copy()

            # Fixed-point iteration until delta(sigma_ap) converges below tol.
            p = params_map[band]
            k0, k1, h0, h1, s_val = p["k0"], p["k1"], p["h0"], p["h1"], p["s"]
            for _ in range(max_iter):
                sigma_new = (k0 + k1 * (h0 + h1 * w0) * ln_tr_v) * s0_v - s_val * sca_v
                denom_new = sca_v + np.maximum(sigma_new, 0.0)
                w_new = np.where((sca_v > 0.0) & (denom_new > 0.0), np.clip(sca_v / denom_new, 0.0, 1.0), 0.95)
                diff = float(np.max(np.abs(sigma_new - sigma_cur)))
                sigma_cur = sigma_new
                w0 = w_new
                if diff < tol:
                    break

            sigma_ap[valid] = sigma_cur
            ssa_valid = valid & (sca > 0.0) & ((sca + sigma_ap) > 0.0)
            ssa_out[ssa_valid] = sca[ssa_valid] / (sca[ssa_valid] + sigma_ap[ssa_valid])

        new_series.append(pl.Series(f"sigma_v2010_{band}", sigma_ap, dtype=pl.Float64).fill_nan(None))
        new_series.append(pl.Series(f"ssa_v2010_{band}", ssa_out, dtype=pl.Float64).fill_nan(None))

    return df.with_columns(new_series) if new_series else df


def _angstrom_expr(
    col_a: str,
    wl_a: float,
    col_b: str,
    wl_b: float,
    *,
    min_val: float,
    closed_min: bool,
) -> pl.Expr:
    va = pl.col(col_a).cast(pl.Float64)
    vb = pl.col(col_b).cast(pl.Float64)
    if closed_min:
        cond = va.is_finite() & vb.is_finite() & (va >= min_val) & (vb >= min_val)
    else:
        cond = va.is_finite() & vb.is_finite() & (va > min_val) & (vb > min_val)
    ln_wl_ratio = math.log(float(wl_a) / float(wl_b))
    return (
        pl.when(cond)
        .then(-(va / vb).log() / ln_wl_ratio)
        .otherwise(None)
        .cast(pl.Float64)
    )


def compute_angstrom_exponents(
    df: pl.DataFrame,
    *,
    min_sca_for_sae: float = 0.0,
) -> pl.DataFrame:
    """Compute Scattering (SAE) and Absorption (AAE) Angstrom exponents.

    Evaluates ``-ln(x_1 / x_2) / ln(lambda_1 / lambda_2)`` across Aurora
    450/635 nm scattering (``sae_450_635``, where both bands are finite and
    strictly positive by default, or satisfy ``min_sca_for_sae`` when > 0)
    and PSAP 467/660 nm pairs for Bond et al. (1999) and Virkkula (2010)
    absorption products (where both bands are strictly positive). Neither SAE nor
    AAE outputs are clipped to fixed bounds.

    Parameters
    ----------
    df : polars.DataFrame
        DataFrame containing Aurora ``sca_*`` and/or PSAP ``sigma_*`` (Mm^-1)
        columns.
    min_sca_for_sae : float, optional
        Optional minimum scattering threshold (Mm^-1). Defaults to ``0.0``
        (requiring both channels strictly ``> 0.0`` Mm^-1 and finite).

    Returns
    -------
    polars.DataFrame
        DataFrame augmented with ``sae_450_635`` and available ``aae_*``
        columns (dimensionless).
    """
    sae_specs = (
        (450, 635, "sae_450_635"),
    )
    aae_specs = (
        ("sigma_b1999_nsc_blue", "sigma_b1999_nsc_red", "aae_b1999_nsc_467_660"),
        ("sigma_b1999_blue", "sigma_b1999_red", "aae_b1999_467_660"),
        ("sigma_v2010_blue", "sigma_v2010_red", "aae_v2010_467_660"),
    )
    wl_blue = float(BAND_WAVELENGTHS_NM["blue"])
    wl_red = float(BAND_WAVELENGTHS_NM["red"])

    exprs: list[pl.Expr] = []
    if df.is_empty():
        for w1, w2, out_col in sae_specs:
            if f"sca_{w1}" in df.columns and f"sca_{w2}" in df.columns:
                exprs.append(pl.lit(None, dtype=pl.Float64).alias(out_col))
        for cb, cr, out_col in aae_specs:
            if cb in df.columns and cr in df.columns:
                exprs.append(pl.lit(None, dtype=pl.Float64).alias(out_col))
        return df.with_columns(exprs) if exprs else df

    sae_closed = float(min_sca_for_sae) > 0.0
    sae_min = float(min_sca_for_sae) if sae_closed else 0.0
    for w1, w2, out_col in sae_specs:
        c1, c2 = f"sca_{w1}", f"sca_{w2}"
        if c1 in df.columns and c2 in df.columns:
            exprs.append(
                _angstrom_expr(
                    c1, float(w1), c2, float(w2),
                    min_val=sae_min, closed_min=sae_closed,
                ).alias(out_col)
            )
    for cb, cr, out_col in aae_specs:
        if cb in df.columns and cr in df.columns:
            exprs.append(
                _angstrom_expr(
                    cb, wl_blue, cr, wl_red,
                    min_val=0.0, closed_min=False,
                ).alias(out_col)
            )
    return df.with_columns(exprs) if exprs else df


def _apply_loading_correction(df: pl.DataFrame, cfg: AbsorptionConfig) -> pl.DataFrame:
    if cfg.loading_correction == "none" or df.is_empty():
        return df
    if cfg.loading_correction == "bond1999":
        return apply_bond1999_correction(df, cfg)
    if cfg.loading_correction == "virkkula2010":
        return apply_virkkula2010_correction(apply_bond1999_correction(df, cfg), cfg)
    raise ValueError(f"Unsupported loading_correction: {cfg.loading_correction!r}")


def compute_psap_absorption(df: pl.DataFrame, spot_area_mm2: float = 17.81,
                            resolution: Literal["1m", "1h"] = "1h",
                            config: AbsorptionConfig | None = None) -> pl.DataFrame:
    """Compute counter-derived transmittance and Beer-Lambert absorption.

    Integrates valid modulo-2^40 photon counter deltas into clock-hour bins
    (``resolution="1h"``; Virkkula et al., 2022) or 1-minute steps
    (``resolution="1m"``), derives phase-locked ``tr_recomputed_*``, calculates
    ``sigma_0_*`` (Mm^-1), flags short 10-minute spikes (``spike_10m``), and
    applies the configured filter-loading correction.

    Parameters
    ----------
    df : polars.DataFrame
        1-minute PSAP L1 DataFrame containing ``timestamp``, ``flow_lpm``
        (L/min), firmware ``tr_*``, and ``*_ad_sample``/``*_ad_ref`` counters.
    spot_area_mm2 : float, optional
        Filter spot area in mm^2 when ``config`` is not supplied.
    resolution : {'1m', '1h'}, optional
        Output temporal aggregation interval (default ``'1h'``).
    config : AbsorptionConfig or None, optional
        Optical spot, counter QC, and loading-correction configuration.

    Returns
    -------
    polars.DataFrame
        Optical L1.5 DataFrame with ``spot_id``, ``tr_recomputed_*``,
        ``sigma_0_*`` (Mm^-1), ``spike_10m``, and loading-corrected columns.
    """
    if resolution not in {"1m", "1h"}:
        raise ValueError("resolution must be '1m' or '1h'")
    if df.is_empty():
        return df
    cfg = config or AbsorptionConfig(spot_area_mm2=spot_area_mm2)
    if "timestamp" not in df.columns or "flow_lpm" not in df.columns:
        raise ValueError("Input requires timestamp and flow_lpm columns")
    for band in BANDS:
        for column in (f"{band}_ad_sample", f"{band}_ad_ref", f"tr_{band}"):
            if column not in df.columns:
                raise ValueError(f"Missing required column: {column}")
    df = _add_spot_tracking(df.sort("timestamp"), cfg)
    df = _prepare_counter_data(df, cfg)
    df = _recompute_transmittance(df)
    spot_area_m2 = cfg.spot_area_mm2 * 1e-6
    if resolution == "1h":
        result = _add_sigma_1h(df, spot_area_m2, cfg)
        return _apply_loading_correction(result, cfg)
    result = _add_sigma_1m(df, spot_area_m2, cfg)
    if "sigma_0_green" in result.columns:
        spike = (pl.col("sigma_0_green").abs() > 10. * pl.col("sigma_0_green").rolling_mean(window_size=10, min_samples=3).over("spot_id").abs()).fill_null(False)
        result = result.with_columns(spike.alias("spike_10m"))
    return _apply_loading_correction(result, cfg)


def process_l1_to_l1_5(df_l1: pl.DataFrame, absorption_config: AbsorptionConfig | None = None,
                       flow_config=None, output_path=None,
                       resolution: Literal["1m", "1h"] = "1h",
                       spot_area_mm2: float | None = None) -> pl.DataFrame:
    """Transform L1 minute PSAP telemetry into calibrated optical L1.5 data.

    Runs :func:`compute_psap_absorption` without loading correction first,
    applies flow calibration (if provided) to obtain ``sigma_0_*_q_corrected``
    (Mm^-1), then applies Bond et al. (1999) or Virkkula (2010) loading
    correction to produce ``sigma_b1999_nsc_*`` before optional export.

    Parameters
    ----------
    df_l1 : polars.DataFrame
        1-minute PSAP L1 telemetry DataFrame.
    absorption_config : AbsorptionConfig or None, optional
        Absorption and spot area configuration.
    flow_config : FlowCalibrationConfig or None, optional
        Optional flow calibration preset or segment definition.
    output_path : str, pathlib.Path, or None, optional
        Destination ``.parquet`` or ``.csv`` file path.
    resolution : {'1m', '1h'}, optional
        Output time step (default ``'1h'``).
    spot_area_mm2 : float or None, optional
        Filter spot area override (mm^2) when ``absorption_config`` is ``None``.

    Returns
    -------
    polars.DataFrame
        Calibrated PSAP L1.5 DataFrame at the specified resolution.
    """
    cfg = absorption_config or (
        AbsorptionConfig(spot_area_mm2=spot_area_mm2) if spot_area_mm2 is not None else AbsorptionConfig()
    )
    result = compute_psap_absorption(df_l1, resolution=resolution, config=replace(cfg, loading_correction="none"))
    if flow_config is not None:
        from .calibration import apply_flow_calibration
        result = apply_flow_calibration(result, flow_config)
    result = _apply_loading_correction(result, cfg)
    _save(result, output_path)
    return result
