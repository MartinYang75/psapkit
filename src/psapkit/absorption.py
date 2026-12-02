"""PSAP spot tracking, counter-based transmittance and absorption inversion."""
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
        """Return the Dome C preset with empirical effective spot area 18.9 mm^2."""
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
    delta = pl.col(column).cast(pl.Int64).diff()
    return ((delta % MOD_40BIT) + MOD_40BIT) % MOD_40BIT


def _prepare_counter_data(df: pl.DataFrame, cfg: AbsorptionConfig) -> pl.DataFrame:
    dt = (pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_microseconds() / 1_000_000.0
    df = df.with_columns(dt.alias("step_dt_seconds"))
    exprs = []
    for band in BANDS:
        delta_sample = _counter_expr(f"{band}_ad_sample")
        delta_ref = _counter_expr(f"{band}_ad_ref")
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
        exprs.append(pl.when(valid).then(spot_area_m2 / volume * (prev.log() - curr.log()) * 1e6).otherwise(None).alias(f"sigma_0_{band}"))
    return df.with_columns(exprs)


def _add_sigma_1h(df: pl.DataFrame, spot_area_m2: float, cfg: AbsorptionConfig) -> pl.DataFrame:
    """Integrate raw 40-bit detector increments in hourly bins, then invert Tr."""
    one_minute = _add_sigma_1m(df, spot_area_m2, cfg)
    one_minute = one_minute.with_columns(
        pl.col("sigma_0_green").rolling_mean(window_size=10, min_samples=5).over("spot_id").alias("_s0_10m_ref_green")
    )
    valid_minutes = one_minute.filter(
        (pl.col("flow_lpm") > cfg.min_flow_lpm)
        & pl.col("step_dt_seconds").is_between(30., 90.)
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
    for col in (f"sca_{wl}", f"sca_{band}"):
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
    clamp_sae: tuple[float, float] = (0.0, 2.0),
    default_sae: float = 1.3,
) -> pl.DataFrame:
    """Interpolate Aurora 3000 L2 scattering (450/525/635 nm) to PSAP bands (467/530/660 nm).

    Preserves all original Aurora scattering/backscatter columns (`sca_450/525/635`,
    `bsc_450/525/635`) alongside the interpolated `sca_467`, `sca_530`, `sca_660` columns.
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

    pair_candidates: dict[int, tuple[tuple[str, ...], tuple[tuple[int, int], ...]]] = {
        450: (("sae_eff_450", "SAE_L2_450_525", "SAE_L2_450_635", "SAE", "sae"), ((450, 525), (450, 635))),
        525: (("sae_eff_525", "SAE_L2_525_635", "SAE_L2_450_525", "SAE_L2_450_635", "SAE", "sae"), ((525, 635), (450, 525), (450, 635))),
        635: (("sae_eff_635", "SAE_L2_525_635", "SAE_L2_450_635", "SAE", "sae"), ((525, 635), (450, 635))),
    }
    lo, hi = float(clamp_sae[0]), float(clamp_sae[1])
    interp_exprs: list[pl.Expr] = []
    for src_wl, dst_wl, _ in AURORA_TO_PSAP_MAP:
        src_col = f"sca_{src_wl}"
        if src_col not in out.columns:
            continue
        col_names, pairs = pair_candidates[src_wl]
        candidates: list[pl.Expr] = [_finite_expr(pl.col(c)) for c in col_names if c in out.columns]
        for wl_a, wl_b in pairs:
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
            .alias(f"sca_{dst_wl}")
        )
    return out.with_columns(interp_exprs) if interp_exprs else out


def apply_bond1999_correction(df: pl.DataFrame, config: AbsorptionConfig | None = None) -> pl.DataFrame:
    """Apply Bond et al. (1999) + Ogren (2010) loading and scattering subtraction."""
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
    """Apply Virkkula (2010, Table 1) 5-parameter iterative loading and scattering correction."""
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
    """Compute counter-derived Tr and Beer-Lambert absorption at 1h (default) or 1m."""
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
    """Create optical L1.5 and optional flow-corrected fields."""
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
